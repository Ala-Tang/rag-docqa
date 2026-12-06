"""多轮对话检索评测：同一批追问，比较四种“拿什么去检索”。

    uv run --env-file .env python -m ragqa.eval_conversation

(a) raw      只用追问原话；
(b) concat   把前面几轮的问题和回答直接拼在追问前面；
(c) rewrite  Claude Haiku 结合历史改写成独立问题（真实 API 调用）；
(d) gold     SQuAD 原题，也就是人写的独立问题，作为上限。

检索统一用 hybrid + rerank（项目里最好的配置），指标和单轮评测一样：Recall@1/@5、MRR@10，
Recall 带 95% Wilson 置信区间。数据来自 ragqa.build_conversations 造的合成集。

输出 results/conversation.json、results/conversation.md、results/conversation.turns.jsonl（每轮的四个查询和排名）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ragqa import config
from ragqa.build_conversations import DEFAULT_OUT, load_conversations
from ragqa.conversation import (
    ClaudeConversationRewriter,
    ConcatenationRewriter,
    ConversationRewriter,
    IdentityRewriter,
    RewriteError,
    Turn,
    estimate_cost_usd,
)
from ragqa.data import Question
from ragqa.evaluate import QueryRun, run_system, summarize_retrieval
from ragqa.metrics import normalize_answer, recall_at_k, token_f1

VARIANTS = ("raw", "history", "concat", "rewrite", "gold")
VARIANT_LABELS = {
    "raw": "(a) 只用追问原话",
    "history": "(诊断) 只用历史、不看追问",
    "concat": "(b) 历史 + 追问直接拼接",
    "rewrite": "(c) Claude 改写",
    "gold": "(d) SQuAD 原题（上限）",
}


@dataclass(frozen=True)
class FollowUpCase:
    conv_id: str
    turn: int  # 在对话里是第几轮，从 1 开始
    qid: str
    history: tuple[Turn, ...]  # 之前各轮的 (用户原话, 标准答案)
    question: str  # 这一轮的追问原话
    gold_rewrite: str
    gold_pid: int


def follow_up_cases(conversations: Sequence[Mapping]) -> list[FollowUpCase]:
    """把对话展开成要评测的追问。历史里放的是用户当时的原话和 SQuAD 标准答案；
    被质量检查丢掉的追问不评测，但仍然留在后面轮次的历史里（对话本身没有变）。"""
    cases: list[FollowUpCase] = []
    for conversation in conversations:
        history: list[Turn] = []
        for number, turn in enumerate(conversation["turns"], start=1):
            if turn["follow_up"] and turn["kept"]:
                cases.append(FollowUpCase(
                    conv_id=conversation["conv_id"], turn=number, qid=turn["qid"], history=tuple(history),
                    question=turn["question"], gold_rewrite=turn["gold_rewrite"], gold_pid=turn["gold_pid"],
                ))
            history.append((turn["question"], turn["answers"][0] if turn["answers"] else ""))
    return cases


def topic_shift_cases(cases: Sequence[FollowUpCase]) -> list[FollowUpCase]:
    """压力测试：把每个问题的历史换成另一个对话的历史，当前问题换成独立的 SQuAD 原题。

    模拟用户换了话题：这时历史不但没用，还可能把检索拉回旧话题。正确的改写应该原样返回问题；
    直接拼接会把旧话题的词带进查询。历史来自列表另一半里第一个不同对话、不同段落的追问，结果确定。
    """
    shifted: list[FollowUpCase] = []
    n = len(cases)
    for i, case in enumerate(cases):
        j = (i + n // 2) % n
        for _ in range(n):
            donor = cases[j]
            if donor.conv_id != case.conv_id and donor.gold_pid != case.gold_pid:
                break
            j = (j + 1) % n
        else:
            raise ValueError("need at least two conversations about different passages")
        shifted.append(FollowUpCase(
            conv_id=case.conv_id, turn=case.turn, qid=case.qid, history=donor.history,
            question=case.gold_rewrite, gold_rewrite=case.gold_rewrite, gold_pid=case.gold_pid,
        ))
    return shifted


def rewrite_all(
    rewriter: ConversationRewriter, cases: Sequence[FollowUpCase], workers: int = 1
) -> tuple[list[str], list[str]]:
    """对每个追问调用改写器。失败的退回原话并记下原因，不让一次失败拖垮整个评测。"""
    errors: list[str] = [""] * len(cases)

    def one(index: int) -> str:
        case = cases[index]
        try:
            return rewriter.rewrite(case.history, case.question)
        except RewriteError as exc:
            errors[index] = exc.kind
            return case.question

    if workers <= 1:
        queries = [one(i) for i in range(len(cases))]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            queries = list(pool.map(one, range(len(cases))))
    return queries, errors


def build_queries(
    cases: Sequence[FollowUpCase], rewriter: ConversationRewriter, workers: int = 1
) -> tuple[dict[str, list[str]], list[str]]:
    identity, concat = IdentityRewriter(), ConcatenationRewriter()
    rewritten, errors = rewrite_all(rewriter, cases, workers)
    queries = {
        "raw": [identity.rewrite(c.history, c.question) for c in cases],
        # 诊断用：只拿历史去检索。这个合成集里每一轮都出自同一个段落，历史本身就指向标准段落，
        # 这一行能看出 concat 的分数有多少是“历史泄露了答案段落”带来的。
        "history": [concat.rewrite(c.history, "").strip() for c in cases],
        "concat": [concat.rewrite(c.history, c.question) for c in cases],
        "rewrite": rewritten,
        "gold": [c.gold_rewrite for c in cases],
    }
    return queries, errors


def as_questions(cases: Sequence[FollowUpCase], texts: Sequence[str]) -> list[Question]:
    """包装成 evaluate.run_system 认识的 Question，复用单轮评测的检索和统计代码。"""
    return [Question(qid=c.qid, text=t, answers=(), gold_pid=c.gold_pid) for c, t in zip(cases, texts)]


def paired_vs_raw(cases: Sequence[FollowUpCase], runs: Mapping[str, Sequence[QueryRun]], k: int = 1) -> dict:
    """逐题配对比较：相对只用原话，有多少题从没命中变成命中（赢），多少题反过来（输）。"""
    result = {}
    for name in runs:
        if name == "raw":
            continue
        wins = losses = 0
        for case, base, other in zip(cases, runs["raw"], runs[name]):
            a, b = recall_at_k(base.pids, case.gold_pid, k), recall_at_k(other.pids, case.gold_pid, k)
            wins += b > a
            losses += b < a
        result[name] = {"wins": wins, "losses": losses}
    return result


def pick_examples(cases, queries, runs, limit: int = 4) -> dict[str, list[dict]]:
    """好例子：原话第 1 名没命中、改写后命中；坏例子：改写后前 5 名都没有、原题第 1 名命中。"""

    def row(i: int) -> dict:
        case = cases[i]
        return {
            "history": [list(turn) for turn in case.history], "follow_up": case.question,
            "rewrite": queries["rewrite"][i], "gold": case.gold_rewrite,
            "rank_of_gold_passage": {
                name: (runs[name][i].pids.index(case.gold_pid) + 1 if case.gold_pid in runs[name][i].pids else None)
                for name in runs
            },
        }

    good, bad = [], []
    for i, case in enumerate(cases):
        hit = {name: recall_at_k(runs[name][i].pids, case.gold_pid, 1) for name in runs}
        if hit["rewrite"] and not hit["raw"] and len(good) < limit:
            good.append(row(i))
        if not recall_at_k(runs["rewrite"][i].pids, case.gold_pid, 5) and hit["gold"] and len(bad) < limit:
            bad.append(row(i))
    return {"good": good, "bad": bad}


def rewrite_similarity(cases: Sequence[FollowUpCase], rewritten: Sequence[str]) -> dict:
    """改写和原题有多像：归一化后完全相同的比例、按词的 F1。只是参考，意思对但措辞不同也会扣分。"""
    exact = sum(normalize_answer(r) == normalize_answer(c.gold_rewrite) for c, r in zip(cases, rewritten))
    f1 = [token_f1(r, [c.gold_rewrite]) for c, r in zip(cases, rewritten)]
    return {"exact": exact / len(cases) if cases else 0.0, "token_f1": sum(f1) / len(f1) if f1 else 0.0}


def evaluate_cases(
    cases: Sequence[FollowUpCase],
    queries: Mapping[str, Sequence[str]],
    retrieve_runs: Callable[[list[Question]], list[QueryRun]],
) -> tuple[dict, dict[str, list[QueryRun]]]:
    runs: dict[str, list[QueryRun]] = {}
    summary: dict = {}
    for name in VARIANTS:
        started = time.perf_counter()
        # 查询和前面某个变体一字不差时直接复用结果（换话题模式下 raw 和 gold 是同一句）。
        same = next((done for done in runs if list(queries[done]) == list(queries[name])), None)
        runs[name] = runs[same] if same else retrieve_runs(as_questions(cases, queries[name]))
        summary[name] = summarize_retrieval(as_questions(cases, queries[name]), runs[name])
        row = summary[name]
        print(f"{name:8} R@1={row['recall@1']:.3f} R@5={row['recall@5']:.3f} MRR@10={row['mrr@10']:.3f} "
              f"({time.perf_counter() - started:.0f}s)", file=sys.stderr)
    return summary, runs


def render_markdown(report: dict) -> str:
    cfg = report["config"]
    usage = report["rewrite"]["usage"]
    cost = report["rewrite"]["estimated_cost_usd"]
    lines = [
        "# 多轮对话检索评测（合成数据）",
        "",
        f"命令：`{report['command']}`",
        "",
        f"数据：{cfg['data']}，{cfg['conversations']} 个对话，评测其中 {cfg['follow_ups']} 个通过质量检查的追问。"
        "对话是用 Claude 把 SQuAD dev 的问题改写成追问造出来的，不是真人对话（见 docs/notes/conversation.md）。",
        f"检索：{cfg['system']}，语料 {cfg['passages']} 个段落。改写模型 {cfg['rewrite_model']}，effort {cfg['rewrite_effort']}。",
        "",
    ]
    if cfg.get("mode") == "topic_shift":
        lines += [
            "**换话题压力测试**：每个问题的历史换成另一个对话（另一个段落）的历史，当前问题是独立的 SQuAD 原题，"
            "所以 (a) 和 (d) 是同一句话。理想的改写器应该原样返回问题；这一组看的是历史“帮倒忙”时各方法掉多少。",
            "",
        ]
    lines += [
        "| 查询 | Recall@1 | 95% CI | Recall@5 | 95% CI | MRR@10 | 相对 (a) 在 R@1 上 赢/输 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in VARIANTS:
        row = report["retrieval"][name]
        paired = report["paired_vs_raw_r1"].get(name)
        vs = f"{paired['wins']} / {paired['losses']}" if paired else "—"
        ci1, ci5 = row["recall@1_ci95"], row["recall@5_ci95"]
        lines.append(
            f"| {VARIANT_LABELS[name]} | {row['recall@1']:.3f} | [{ci1[0]:.3f}, {ci1[1]:.3f}] | {row['recall@5']:.3f} | "
            f"[{ci5[0]:.3f}, {ci5[1]:.3f}] | {row['mrr@10']:.3f} | {vs} |"
        )
    sim = report["rewrite"]["similarity_to_gold"]
    if cfg.get("mode") != "topic_shift":
        lines += [
            "",
            "注意“只用历史”这一行：这个合成集里每一轮都出自同一个段落，光拿历史去检索就能找到标准段落，"
            "所以 (b) 拼接和 (c) 改写的高分有一部分来自历史本身，不能当成真实多轮场景的效果。"
            "历史有误导时的表现见换话题压力测试（results/conversation-shift.md）。",
        ]
    lines += [
        "",
        "## 改写本身",
        "",
        f"- 调用 {usage['calls']} 次，输入 {usage['input_tokens']} token，输出 {usage['output_tokens']} token（含思考）。"
        + (f"按公布价格估算约 ${cost:.4f}。" if cost is not None else "不知道这个模型的价格，没有估算花费。"),
        f"- 失败退回原话：{report['rewrite']['failures']}。",
        f"- 和 SQuAD 原题完全一致（归一化后）：{sim['exact']:.3f}；按词 F1：{sim['token_f1']:.3f}。",
        "",
    ]
    for kind, title in (("good", "改写救回来的例子（原话第 1 名没命中，改写后命中）"),
                        ("bad", "改写没救回来的例子（改写后前 5 名都没有，原题第 1 名命中）")):
        lines += [f"## {title}", ""]
        examples = report["examples"][kind]
        if not examples:
            lines += ["（没有）", ""]
        for ex in examples:
            history = " / ".join(f"Q: {q}  A: {a}" for q, a in ex["history"])
            ranks = ex["rank_of_gold_passage"]
            lines += [
                f"- 历史：{history}",
                f"  - 追问：{ex['follow_up']}",
                f"  - Claude 改写：{ex['rewrite']}",
                f"  - SQuAD 原题：{ex['gold']}",
                "  - 标准段落的名次：" + "，".join(f"{n} {ranks[n] if ranks[n] else '>10'}" for n in VARIANTS),
            ]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Conversational retrieval: raw vs concat vs LLM rewrite vs gold.")
    parser.add_argument("--data", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=0, help="only the first N follow-ups (0 = all)")
    parser.add_argument("--workers", type=int, default=4, help="parallel rewrite calls")
    parser.add_argument("--name", default=None, help="prefix of the output files in results/")
    parser.add_argument("--topic-shift", action="store_true",
                        help="stress test: unrelated history + standalone question (see topic_shift_cases)")
    args = parser.parse_args()
    args.name = args.name or ("conversation-shift" if args.topic_shift else "conversation")

    from ragqa.pipeline import load_pipeline

    conversations = load_conversations(args.data)
    cases = follow_up_cases(conversations)
    if args.limit > 0:
        cases = cases[: args.limit]
    if args.topic_shift:
        cases = topic_shift_cases(cases)
    rewriter = ClaudeConversationRewriter()
    queries, errors = build_queries(cases, rewriter, workers=args.workers)
    print(f"rewrite usage: {rewriter.usage}", file=sys.stderr)

    pipeline = load_pipeline(config.INDEX_DIR / "paragraph", with_reranker=True)
    retriever = pipeline.retriever
    if retriever.reranker is None:
        raise SystemExit("reranker model not found locally; run `uv run python -m ragqa.download` first")
    summary, runs = evaluate_cases(
        cases, queries, lambda qs: run_system(retriever, qs, "hybrid", True, top_k=10, fetch_k=10)
    )

    failures: dict[str, int] = {}
    for kind in errors:
        if kind:
            failures[kind] = failures.get(kind, 0) + 1
    report = {
        "command": ("uv run --env-file .env python -m ragqa.eval_conversation " + " ".join(sys.argv[1:])).strip(),
        "config": {
            "data": args.data.relative_to(config.PROJECT_ROOT).as_posix() if args.data.is_relative_to(config.PROJECT_ROOT) else str(args.data),
            "conversations": len(conversations),
            "follow_ups": len(cases),
            "system": "hybrid+rerank",
            "passages": len({c.pid for c in retriever.chunks}),
            "rewrite_model": rewriter.model,
            "rewrite_effort": rewriter.effort,
            "concat": "最近 3 轮的问题和标准答案 + 追问",
            "mode": "topic_shift" if args.topic_shift else "follow_up",
        },
        "retrieval": summary,
        "paired_vs_raw_r1": paired_vs_raw(cases, runs, k=1),
        "rewrite": {
            "usage": rewriter.usage,
            "estimated_cost_usd": estimate_cost_usd(rewriter.usage, rewriter.model),
            "failures": failures,
            "similarity_to_gold": rewrite_similarity(cases, queries["rewrite"]),
        },
        "examples": pick_examples(cases, queries, runs),
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / f"{args.name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (config.RESULTS_DIR / f"{args.name}.md").write_text(render_markdown(report), encoding="utf-8")
    with (config.RESULTS_DIR / f"{args.name}.turns.jsonl").open("w", encoding="utf-8") as handle:
        for i, case in enumerate(cases):
            handle.write(json.dumps({
                "conv_id": case.conv_id, "turn": case.turn, "qid": case.qid, "gold_pid": case.gold_pid,
                "history": [list(t) for t in case.history],
                "queries": {name: queries[name][i] for name in VARIANTS},
                "pids": {name: runs[name][i].pids for name in VARIANTS},
                "rewrite_error": errors[i] or None,
            }, ensure_ascii=False) + "\n")
    print(json.dumps({k: {m: summary[k][m] for m in ("recall@1", "recall@5", "mrr@10")} for k in VARIANTS}, indent=2))
    print(f"rewrite usage {rewriter.usage}, estimated ${report['rewrite']['estimated_cost_usd']}")
    print(f"wrote {config.RESULTS_DIR / (args.name + '.md')}")


if __name__ == "__main__":
    main()
