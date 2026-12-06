"""端到端评测自适应路由 RAG：四个系统在同一批问题上比准确率、拒答、调用次数、token 和延迟。

    uv run --env-file .env python -m ragqa.eval_adaptive --per-type 50 --squad 100 --name adaptive
    uv run --env-file .env python -m ragqa.eval_adaptive --per-type 3 --squad 2 --offset 60 --name adaptive-probe

两个题池分开检索（各用各的索引），合在一起报总数：
- MultiHop-RAG：每种题型（comparison / inference / temporal / null）各抽 per_type 个，用 data/index/multihop。
  期望路线：null -> refuse，其余 -> multi。
- SQuAD：抽 squad 个问题，用 data/index/paragraph。期望路线：single。
  真实系统里两个库会一起搜；这里分开，是为了让每个问题只和它自己的语料比，结论更干净。

四个系统：
    always-single   每题都只检索一次
    always-multi    每题都拆子问题、多次检索
    adaptive-llm    Haiku 路由器决定路线
    adaptive-rule   规则路由器决定路线（不调 API）
每个问题的“单跳结果”和“多跳结果”各算一次，自适应系统按路由结果挑其中一个，再加上路由这一步的耗时和 token。
另外报告 adaptive-llm 加上忠实性兜底（Haiku 检查答案是否被段落支持）之后的结果。

所有 API 结果缓存在 data/adaptive/llm-cache.jsonl，重跑不再花钱；缓存命中时照样计入当时记下的 token 和耗时。
先用 --workers 个线程并发把缓存填好（只为省总时间，这一遍不计时），再单线程正式跑一遍，检索延迟在这一遍里测。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from ragqa import config
from ragqa.adaptive import (
    HAIKU,
    AdaptiveRAG,
    AnswerGenerator,
    ClaudeRouter,
    Decomposer,
    LLMError,
    RouteDecision,
    Router,
    RuleRouter,
    Step,
    StructuredLLM,
    Trace,
    Verifier,
)
from ragqa.data import load_squad, sample_questions
from ragqa.metrics import contains_answer, mean, normalize_answer, percentile, wilson_interval
from ragqa.multihop_data import INDEX_NAME, NULL_ANSWER, QUESTION_TYPES, load_articles, load_queries, stratified_sample

CACHE_PATH = config.DATA_DIR / "adaptive" / "llm-cache.jsonl"
TRACES_DIR = config.DATA_DIR / "adaptive"
# Anthropic 公布的 Claude Haiku 5.5 价格（美元 / 百万 token，提示词不超过 10 万 token 时）。只用来估算。
PRICE_IN, PRICE_OUT = 0.10, 0.50
SYSTEMS = ("always-single", "always-multi", "adaptive-llm", "adaptive-rule")


@dataclass
class Item:
    """评测里的一个问题。"""

    pool: str  # multihop / squad
    qid: str
    text: str
    answers: tuple[str, ...]
    qtype: str  # MultiHop 的题型；SQuAD 记为 squad
    expected_route: str
    evidence_pids: tuple[int, ...] = ()


@dataclass
class Result:
    item: Item
    decisions: dict[str, RouteDecision]
    paths: dict[str, Trace]  # single / multi
    systems: dict[str, Trace] = field(default_factory=dict)


def is_correct(item: Item, trace: Trace) -> bool:
    """MultiHop：null 题拒答才算对；其余题，归一化后标准答案出现在回答里就算对（和数据集自带评测的做法一致），
    Yes/No 题要求回答的第一个词就是 yes / no。SQuAD：任一标准答案出现在回答里。
    """
    if item.pool == "multihop" and item.answers == (NULL_ANSWER,):
        return trace.refused
    if trace.refused:
        return False
    if item.pool == "squad":
        return bool(contains_answer(trace.answer, item.answers))
    predicted = normalize_answer(trace.answer).split()
    for gold in item.answers:
        tokens = normalize_answer(gold).split()
        if tokens in (["yes"], ["no"]):
            if predicted[:1] == tokens:
                return True
        elif tokens and any(predicted[i : i + len(tokens)] == tokens for i in range(len(predicted) - len(tokens) + 1)):
            return True
    return False


def compose(decision: RouteDecision | None, paths: dict[str, Trace], question: str) -> Trace:
    """按路由结果挑单跳或多跳的结果，前面加上路由这一步。decision 为 None 表示固定路线。"""
    if decision is None:
        raise ValueError("decision required")
    if decision.route == "refuse":
        trace = Trace(question, "refuse", decision.reason, decision.router, refusal_reason="router")
    else:
        chosen = paths[decision.route]
        trace = Trace(**{**chosen.__dict__, "steps": list(chosen.steps)})
        trace.route, trace.route_reason, trace.router = decision.route, decision.reason, decision.router
    trace.steps.insert(
        0,
        Step(
            "route",
            decision.latency_ms,
            input_tokens=decision.input_tokens,
            output_tokens=decision.output_tokens,
            api_call=decision.api_calls > 0,
            detail=decision.reason,
        ),
    )
    return trace


def run_item(item: Item, pipeline: AdaptiveRAG, routers: dict[str, Router]) -> Result:
    decisions: dict[str, RouteDecision] = {}
    for name, router in routers.items():
        started = time.perf_counter()
        try:
            decisions[name] = router.route(item.text)
        except LLMError as exc:
            decisions[name] = RouteDecision("single", f"router failed ({exc.kind}); defaulted to single", router.name, latency_ms=(time.perf_counter() - started) * 1000.0, api_calls=1)
    paths = {route: pipeline.answer(item.text, route=route) for route in ("single", "multi")}
    result = Result(item, decisions, paths)
    result.systems["always-single"] = paths["single"]
    result.systems["always-multi"] = paths["multi"]
    result.systems["adaptive-llm"] = compose(decisions["llm"], paths, item.text)
    result.systems["adaptive-rule"] = compose(decisions["rule"], paths, item.text)
    return result


def add_fallback(result: Result, pipeline: AdaptiveRAG, verifier: Verifier) -> None:
    base = result.systems["adaptive-llm"]
    trace = Trace(**{**base.__dict__, "steps": list(base.steps)})
    if trace.route != "refuse":
        pipeline.verify(trace, verifier)
    result.systems["adaptive-llm+fallback"] = trace


def evidence_in_context(item: Item, trace: Trace, pid_of: dict[int, int]) -> tuple[float, float]:
    """上下文里覆盖了几成证据文章、是否覆盖全部。只对 MultiHop 有答案的题有意义。"""
    wanted = set(item.evidence_pids)
    got = {pid_of[c] for c in trace.context_chunk_ids} & wanted
    return len(got) / len(wanted), float(got == wanted)


def system_summary(results: Sequence[Result], name: str) -> dict:
    traces = [r.systems[name] for r in results]
    items = [r.item for r in results]
    n = len(results)
    correct = sum(is_correct(i, t) for i, t in zip(items, traces))
    null = [(i, t) for i, t in zip(items, traces) if i.answers == (NULL_ANSWER,)]
    answerable = [(i, t) for i, t in zip(items, traces) if i.answers != (NULL_ANSWER,)]
    ans_correct = sum(is_correct(i, t) for i, t in answerable)
    latencies = [t.latency_ms for t in traces]
    calls = [t.api_calls for t in traces]
    tin = [t.input_tokens for t in traces]
    tout = [t.output_tokens for t in traces]
    return {
        "questions": n,
        "accuracy": correct / n if n else 0.0,
        "accuracy_ci95": list(wilson_interval(correct, n)),
        "answerable_questions": len(answerable),
        "answerable_accuracy": ans_correct / len(answerable) if answerable else None,
        "null_questions": len(null),
        "null_refusal_rate": mean([float(t.refused) for _, t in null]) if null else None,
        "false_refusal_rate": mean([float(t.refused) for _, t in answerable]) if answerable else None,
        "api_calls": mean(calls),
        "input_tokens": mean(tin),
        "output_tokens": mean(tout),
        "cost_usd_per_1k": 1000 * (mean(tin) * PRICE_IN + mean(tout) * PRICE_OUT) / 1e6,
        "latency_ms": {"mean": mean(latencies), "p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
        "routes": dict(Counter(t.route for t in traces)),
        "fallbacks": sum(t.fallback is not None for t in traces),
    }


def router_summary(results: Sequence[Result], name: str) -> dict:
    pairs = [(r.item.expected_route, r.decisions[name].route) for r in results]
    confusion: dict[str, dict[str, int]] = {}
    for expected, got in pairs:
        confusion.setdefault(expected, Counter())[got] += 1  # type: ignore[arg-type]
    correct = sum(e == g for e, g in pairs)
    return {
        "accuracy": correct / len(pairs) if pairs else 0.0,
        "accuracy_ci95": list(wilson_interval(correct, len(pairs))),
        "confusion": {e: dict(c) for e, c in confusion.items()},
        "questions": len(pairs),
    }


def fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def system_table(block: dict, names: Sequence[str]) -> list[str]:
    lines = [
        "| 系统 | 准确率 [95% CI] | 有答案题准确率 | null 题拒答率 | 有答案题误拒率 | API 调用/题 | 输入 token/题 | 输出 token/题 | 每千题约 USD | 平均延迟 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in names:
        row = block[name]
        ci = row["accuracy_ci95"]
        lines.append(
            f"| {name} | {row['accuracy']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {fmt(row['answerable_accuracy'])} | "
            f"{fmt(row['null_refusal_rate'])} | {fmt(row['false_refusal_rate'])} | {row['api_calls']:.2f} | "
            f"{row['input_tokens']:.0f} | {row['output_tokens']:.0f} | {row['cost_usd_per_1k']:.2f} | {row['latency_ms']['mean']:.0f} |"
        )
    return lines


def render_trace(trace: dict) -> list[str]:
    lines = [
        f"- 问题：{trace['question']}",
        f"- 路由：{trace['route']}（{trace['router']}：{trace['route_reason']}）",
    ]
    if trace["sub_questions"]:
        lines.append("- 子问题：" + "；".join(trace["sub_questions"]))
    for step in trace["steps"]:
        extra = ""
        if step["stage"] == "retrieve":
            extra = f" 查询={step['query'][:80]!r} 块={step['chunk_ids'][:6]} 分数={step['scores'][:3]}"
        elif step["detail"]:
            extra = f" {step['detail'][:120]}"
        tokens = f" token {step['input_tokens']}/{step['output_tokens']}" if step["api_call"] else ""
        lines.append(f"  - {step['stage']} {step['ms']:.0f} ms{tokens}{extra}")
    lines.append(
        f"- 回答：{trace['answer'] or '（拒答）'}；引用 {trace['citations']}；拒答原因 {trace['refusal_reason']}；兜底 {trace['fallback']}"
    )
    lines.append(f"- 合计：{trace['api_calls']} 次 API，token {trace['input_tokens']}/{trace['output_tokens']}，{trace['latency_ms']:.0f} ms")
    return lines


def render_markdown(report: dict) -> str:
    cfg = report["config"]
    names = list(SYSTEMS) + ["adaptive-llm+fallback"]
    lines = [
        "# 自适应路由 RAG 端到端评测",
        "",
        f"命令：`{report['command']}`",
        "",
        f"题目：MultiHop-RAG 每种题型 {cfg['per_type']} 个（共 {cfg['multihop_questions']} 个，含 null 题 {cfg['per_type']} 个，"
        f"种子 {cfg['seed']}，偏移 {cfg['offset']}），加 SQuAD {cfg['squad_questions']} 个（种子 {cfg['seed']}，偏移 0）。"
        f"两个题池各用各的索引。路由、拆题、回答、检查都用 {cfg['model']}（effort={cfg['effort']}）。",
        f"单跳取 {cfg['single_k']} 个块；多跳时原问题和每个子问题各取 {cfg['per_sub']} 个块，轮流合并、去重，最多 {cfg['max_context']} 个。",
        "",
        "准确率：MultiHop 的 null 题拒答才算对；其余题，归一化后标准答案出现在回答里算对（Yes/No 题看第一个词）；SQuAD 题任一标准答案出现在回答里算对。",
        "",
        "## 路由器准确率（期望路线：MultiHop 的 null 题 → refuse，其余 MultiHop 题 → multi，SQuAD → single）",
        "",
        "| 路由器 | 准确率 [95% CI] | 期望 single 判成 s/m/r | 期望 multi 判成 s/m/r | 期望 refuse 判成 s/m/r |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, row in report["routers"].items():
        cells = []
        for expected in ("single", "multi", "refuse"):
            c = row["confusion"].get(expected, {})
            cells.append(f"{c.get('single', 0)}/{c.get('multi', 0)}/{c.get('refuse', 0)}")
        ci = row["accuracy_ci95"]
        lines.append(f"| {name} | {row['accuracy']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | " + " | ".join(cells) + " |")
    for title, key in (("全部问题", "all"), ("MultiHop-RAG", "multihop"), ("SQuAD", "squad")):
        block = report["systems"][key]
        n = block[names[0]]["questions"]
        lines += ["", f"## 系统对比：{title}（{n} 题）", ""] + system_table(block, names)
    lines += ["", "## MultiHop-RAG 按题型的准确率", "", "| 系统 | " + " | ".join(QUESTION_TYPES) + " |", "| --- |" + " --- |" * len(QUESTION_TYPES)]
    for name in names:
        cells = [fmt(report["by_type"][name].get(t)) for t in QUESTION_TYPES]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    ev = report["evidence_in_context"]
    lines += [
        "",
        "## 上下文里有没有证据（MultiHop 有答案的题）",
        "",
        "| 路线 | 证据文章覆盖率 | 全部证据文章都在 |",
        "| --- | --- | --- |",
        f"| 单跳（6 个块） | {ev['single'][0]:.3f} | {ev['single'][1]:.3f} |",
        f"| 多跳（最多 10 个块） | {ev['multi'][0]:.3f} | {ev['multi'][1]:.3f} |",
    ]
    fb = report["fallback"]
    lines += [
        "",
        "## 忠实性兜底（adaptive-llm 之上）",
        "",
        f"检查了 {fb['checked']} 个非拒答回答，兜底触发 {fb['fired']} 次（无有效引用 {fb['no_citation']} 次，检查器判为不支持 {fb['unsupported']} 次）。"
        f"触发后的答案换成抽取式基线挑出的原文句子。",
    ]
    usage = report["usage"]
    lines += [
        "",
        "## API 用量和花费",
        "",
        f"- 这张表用到的全部调用（每次调用算一次，含缓存命中的）：{usage['calls']} 次，输入 {usage['input_tokens']:,} token，输出 {usage['output_tokens']:,} token"
        f"（含思考 token），按 Haiku 5.5 公布价（输入 0.10、输出 0.50 美元 / 百万 token）约 {usage['cost_usd']:.3f} 美元。",
        f"- 其中本次运行真正发出的调用：{usage['spent']['calls']} 次，输入 {usage['spent']['input_tokens']:,}，输出 {usage['spent']['output_tokens']:,} token。",
        f"- 调用失败：{usage['errors']} 次。",
        "",
        "延迟 = 检索在本机 CPU 上实测的时间 + API 调用的等待时间（缓存里记下的那次调用的实际耗时）。"
        "填缓存那一遍是 4 线程并发调用的，单次调用的等待时间可能比串行时略长；机器上同时还有别的评测进程，检索时间也偏高，只适合横向比较。",
        "",
        "## 三个请求的完整记录",
    ]
    for label, trace in report["examples"]:
        lines += ["", f"### {label}", ""] + render_trace(trace)
    return "\n".join(lines) + "\n"


def load_items(per_type: int, squad: int, seed: int, offset: int) -> tuple[list[Item], list[Item], list]:
    articles = load_articles()
    mh = stratified_sample(load_queries(articles), per_type, seed=seed, offset=offset)
    mh_items = [
        Item(
            "multihop",
            q.qid,
            q.text,
            (q.answer,),
            q.qtype,
            "refuse" if q.qtype == "null_query" else "multi",
            q.evidence_pids,
        )
        for q in mh
    ]
    _, squad_questions = load_squad(config.SQUAD_PATH)
    sq = sample_questions(squad_questions, squad, seed=seed, offset=0) if squad > 0 else []
    sq_items = [Item("squad", q.qid, q.text, q.answers, "squad", "single") for q in sq]
    return mh_items, sq_items, articles


def catalogue(articles: Sequence) -> str:
    sources = sorted({a.source for a in articles})
    months = sorted({a.published_at[:7] for a in articles})
    return (
        f"1. A collection of {len(articles)} English news articles published between {months[0]} and {months[-1]}, "
        f"from these sources: {'; '.join(sources)}.\n"
        "2. A collection of about 2,000 English Wikipedia paragraphs on general topics "
        "(history, science, sport, places, people, organisations)."
    )


def main() -> None:
    from ragqa.pipeline import load_pipeline

    parser = argparse.ArgumentParser(description="End-to-end evaluation of adaptive routing RAG.")
    parser.add_argument("--per-type", type=int, default=50, help="MultiHop-RAG questions per question type")
    parser.add_argument("--squad", type=int, default=100, help="SQuAD questions (single-hop pool)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0, help="offset into each shuffled MultiHop question type")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default="adaptive")
    parser.add_argument("--no-fallback", action="store_true")
    args = parser.parse_args()

    mh_items, sq_items, articles = load_items(args.per_type, args.squad, args.seed, args.offset)
    llm = StructuredLLM(HAIKU, cache_path=CACHE_PATH)
    decomposer, generator, verifier = Decomposer(llm), AnswerGenerator(llm), Verifier(llm)
    routers: dict[str, Router] = {
        "llm": ClaudeRouter(llm, catalogue(articles)),
        "rule": RuleRouter({a.source for a in articles}),
    }
    pools = {
        "multihop": (mh_items, load_pipeline(config.INDEX_DIR / INDEX_NAME, with_reranker=True).retriever),
        "squad": (sq_items, load_pipeline(config.INDEX_DIR / "paragraph", with_reranker=True).retriever),
    }
    pipelines = {name: AdaptiveRAG(retriever, decomposer, generator) for name, (_, retriever) in pools.items()}
    jobs = [(item, name) for name, (items, _) in pools.items() for item in items]

    def one(item: Item, pool: str) -> Result:
        result = run_item(item, pipelines[pool], routers)
        if not args.no_fallback:
            add_fallback(result, pipelines[pool], verifier)
        return result

    # 第一遍：并发填缓存，不计时。
    started = time.perf_counter()
    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, item, name) for item, name in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001 - 预取失败不影响第二遍
                errors += 1
                print(f"prefetch error: {exc!r}", file=sys.stderr)
            if done % 25 == 0 or done == len(futures):
                print(f"[prefetch] {done}/{len(futures)} ({time.perf_counter() - started:.0f}s) spent={llm.spent}", flush=True)

    # 第二遍：单线程正式跑，API 全部命中缓存，检索延迟在这一遍测。
    for _, (items, retriever) in pools.items():
        for item in items[:3]:
            retriever.retrieve(item.text, top_k=6, mode="hybrid", rerank=True)
    results: list[Result] = []
    for i, (item, name) in enumerate(jobs, start=1):
        results.append(one(item, name))
        if i % 50 == 0 or i == len(jobs):
            print(f"[eval] {i}/{len(jobs)} ({time.perf_counter() - started:.0f}s)", flush=True)

    names = list(SYSTEMS) + ([] if args.no_fallback else ["adaptive-llm+fallback"])
    by_pool = {"all": results, "multihop": [r for r in results if r.item.pool == "multihop"], "squad": [r for r in results if r.item.pool == "squad"]}
    pid_of = {c.chunk_id: c.pid for c in pools["multihop"][1].chunks}
    mh_answerable = [r for r in by_pool["multihop"] if r.item.expected_route == "multi"]
    evidence = {
        route: tuple(mean(v) for v in zip(*[evidence_in_context(r.item, r.paths[route], pid_of) for r in mh_answerable])) if mh_answerable else (0.0, 0.0)
        for route in ("single", "multi")
    }
    fb_traces = [r.systems.get("adaptive-llm+fallback") for r in results]
    base_traces = [r.systems["adaptive-llm"] for r in results]
    checked = [(b, f) for b, f in zip(base_traces, fb_traces) if f is not None and not b.refused]
    fired = [(b, f) for b, f in checked if f.fallback and f.fallback.startswith("unsupported")]

    # 这张表用到的每一次 API 调用各算一次：路由（LLM 路由器）、单跳和多跳两条路线、兜底检查。
    used_calls = used_in = used_out = 0
    for r in results:
        steps = [Step("route", 0.0, input_tokens=r.decisions["llm"].input_tokens, output_tokens=r.decisions["llm"].output_tokens, api_call=True)]
        steps += r.paths["single"].steps + r.paths["multi"].steps
        fb = r.systems.get("adaptive-llm+fallback")
        if fb is not None:
            steps += [s for s in fb.steps if s.stage == "verify"]
        used_calls += sum(s.api_call for s in steps)
        used_in += sum(s.input_tokens for s in steps)
        used_out += sum(s.output_tokens for s in steps)
    report = {
        "command": ("uv run --env-file .env python -m ragqa.eval_adaptive " + " ".join(sys.argv[1:])).strip(),
        "config": {
            "per_type": args.per_type,
            "multihop_questions": len(mh_items),
            "squad_questions": len(sq_items),
            "seed": args.seed,
            "offset": args.offset,
            "model": HAIKU,
            "effort": llm.effort,
            "single_k": pipelines["multihop"].single_k,
            "per_sub": pipelines["multihop"].per_sub,
            "max_context": pipelines["multihop"].max_context,
            "rerank_depth": pools["multihop"][1].rerank_depth,
        },
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count()},
        "routers": {name: router_summary(results, name) for name in routers},
        "routers_by_pool": {pool: {name: router_summary(rs, name) for name in routers} for pool, rs in by_pool.items() if pool != "all"},
        "systems": {key: {name: system_summary(rs, name) for name in names} for key, rs in by_pool.items()},
        "by_type": {
            name: {
                t: mean([float(is_correct(r.item, r.systems[name])) for r in by_pool["multihop"] if r.item.qtype == t])
                for t in QUESTION_TYPES
            }
            for name in names
        },
        "evidence_in_context": evidence,
        "fallback": {
            "checked": len(checked),
            "fired": len(fired),
            "no_citation": sum(f.fallback == "unsupported: no valid citation" for _, f in fired),
            "unsupported": sum(f.fallback != "unsupported: no valid citation" for _, f in fired),
        },
        "usage": {
            "calls": used_calls,
            "input_tokens": used_in,
            "output_tokens": used_out,
            "spent": llm.spent,
            "errors": errors,
        },
    }
    usage = report["usage"]
    usage["cost_usd"] = (usage["input_tokens"] * PRICE_IN + usage["output_tokens"] * PRICE_OUT) / 1e6
    usage["note"] = "calls / tokens: every distinct API call this table depends on, counted once (cached or not)"

    # 三个示例：一道 SQuAD 单跳、一道多跳答对、一道 null 题。
    examples = []
    for label, pick in (
        ("SQuAD 题，adaptive-llm", lambda r: r.item.pool == "squad"),
        ("MultiHop 多跳题，adaptive-llm", lambda r: r.item.expected_route == "multi" and r.systems["adaptive-llm"].route == "multi"),
        ("MultiHop null 题，adaptive-llm", lambda r: r.item.expected_route == "refuse"),
    ):
        found = next((r for r in results if pick(r)), None)
        if found is not None:
            examples.append((f"{label}（{found.item.qid}，标准答案 {found.item.answers[0]!r}）", found.systems["adaptive-llm"].to_dict()))
    report["examples"] = examples

    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    with (TRACES_DIR / f"{args.name}.traces.jsonl").open("w", encoding="utf-8") as handle:
        for r in results:
            row = {
                "pool": r.item.pool,
                "qid": r.item.qid,
                "qtype": r.item.qtype,
                "question": r.item.text,
                "gold": list(r.item.answers),
                "expected_route": r.item.expected_route,
                "routes": {name: d.route for name, d in r.decisions.items()},
                "correct": {name: is_correct(r.item, t) for name, t in r.systems.items()},
                "systems": {name: t.to_dict() for name, t in r.systems.items()},
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / f"{args.name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (config.RESULTS_DIR / f"{args.name}.md").write_text(render_markdown(report), encoding="utf-8")
    for name in names:
        row = report["systems"]["all"][name]
        print(f"{name:22} acc={row['accuracy']:.3f} calls={row['api_calls']:.2f} in={row['input_tokens']:.0f} out={row['output_tokens']:.0f} lat={row['latency_ms']['mean']:.0f}")
    for name, row in report["routers"].items():
        print(f"router {name}: acc={row['accuracy']:.3f} {row['confusion']}")
    print(f"usage: {usage['calls']} cached calls, in={usage['input_tokens']} out={usage['output_tokens']} ~${usage['cost_usd']:.3f}; spent this run {llm.spent}")
    print(f"wrote {config.RESULTS_DIR / (args.name + '.md')}")


if __name__ == "__main__":
    main()
