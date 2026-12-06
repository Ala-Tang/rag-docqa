"""评测纠错式检索：普通的“混合 + 重排”和“纠错检索”放在同一批问题上比。

    uv run --env-file .env python -m ragqa.eval_agentic --sample 500 --tune-sample 500 --name agentic-500
    uv run python -m ragqa.eval_agentic --dry-run --sample 20 --tune-sample 20 --name agentic-dry

流程：
1. 调参集（种子 0、偏移 2000 开始的问题）上：对每个问题都跑一次第一遍检索，
   并且都调一次改写器、算出“如果纠错会得到什么”。然后对每个候选阈值模拟
   “置信度低于阈值就用纠错结果”，选 MRR@10 最高的阈值和置信度信号。
2. 评测集（种子 0、偏移 0 开始的 500 个问题，和其他评测文件同一批）上：同样每题都算出
   两种结果，用第 1 步选好的阈值决定每题用哪一种。阈值在评测集上没有调过。

每题都调一次改写器，是为了同时报告“总是改写”这一行（看改写本身有没有用），
而且换阈值时不用重新花钱。上线时只有被触发的问题才需要调 API，表里的
“按阈值触发时的 token”就是这种用法下的用量。

改写结果缓存在 data/agentic/ 下（不进 git），同一个问题再跑不重复花钱。
--dry-run 用 ScriptedRewriter（原样返回问题），不访问网络，只用来检查流程。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ragqa import config
from ragqa.agentic import (
    REWRITE_MODEL,
    SIGNALS,
    ClaudeRewriter,
    CorrectiveRetriever,
    QueryRewriter,
    Rewrite,
    RewriteError,
    ScriptedRewriter,
    confidence,
    pick_threshold,
)
from ragqa.data import Question, load_squad, sample_questions
from ragqa.evaluate import CUTOFFS, QueryRun, summarize_retrieval
from ragqa.metrics import mean, reciprocal_rank
from ragqa.pipeline import load_pipeline
from ragqa.retriever import unique_pids

CACHE_DIR = config.DATA_DIR / "agentic"
# Anthropic 公布的 Claude Haiku 5.5 价格（美元 / 百万 token，提示词不超过 10 万 token 时）。
# 只用来估算花费；实际账单以控制台为准。
PRICE_PER_MTOK = {"claude-haiku-5-5": (0.10, 0.50)}

BASELINE = "hybrid+rerank（基线）"
CORRECTIVE = "corrective（调参集选的阈值）"
ALWAYS = "always（每题都改写）"


class CachedRewriter:
    """在改写器外面套一层磁盘缓存：按问题原文查，查到就不再调用。

    每条缓存记下当时调用的耗时和 token 数，评测时照样计入延迟和花费，
    所以用缓存不会让纠错检索“看起来更快更便宜”。
    """

    def __init__(self, inner: QueryRewriter, path: Path | None) -> None:
        self.inner = inner
        self.name = inner.name
        self.path = path
        self.entries: dict[str, dict] = {}
        self.new_calls = 0
        self._lock = threading.Lock()
        if path is not None and path.exists():
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        self.entries[row["question"]] = row

    def rewrite(self, question: str) -> Rewrite:
        with self._lock:
            row = self.entries.get(question)
        if row is None:
            try:
                result = self.inner.rewrite(question)
            finally:
                with self._lock:
                    self.new_calls += 1
            row = {
                "question": question,
                "keyword_query": result.keyword_query,
                "hypothetical_passage": result.hypothetical_passage,
                "latency_ms": result.latency_ms,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
            }
            with self._lock:
                self.entries[question] = row
                if self.path is not None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    with self.path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return Rewrite(
            row["keyword_query"],
            row["hypothetical_passage"],
            latency_ms=row["latency_ms"],
            input_tokens=row.get("input_tokens", 0),
            output_tokens=row.get("output_tokens", 0),
        )

    def prefetch(self, questions: Sequence[str], workers: int) -> None:
        """并发地把还没缓存的问题先改写好。失败的跳过，正式跑时会再试一次。

        并发只是为了省总时间；每条缓存记的是那一次调用自己的耗时。
        """
        todo = [q for q in dict.fromkeys(questions) if q not in self.entries]
        if not todo or workers <= 1:
            return
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.rewrite, q) for q in todo]
            for future in as_completed(futures):
                done += 1
                try:
                    future.result()
                except RewriteError as exc:
                    print(f"prefetch failed: {exc.kind}: {exc}", file=sys.stderr)
                if done % 100 == 0 or done == len(todo):
                    print(f"[prefetch] {done}/{len(todo)}", flush=True)

    def tokens(self, question: str) -> tuple[int, int]:
        row = self.entries.get(question, {})
        return row.get("input_tokens", 0), row.get("output_tokens", 0)


@dataclass
class Record:
    """一个问题的两种结果，加上决定用哪一种所需的信息。"""

    qid: str
    question: str
    gold_pid: int
    base_pids: list[int]
    corrected_pids: list[int]
    confidence: dict[str, float]
    first_ms: float
    rewrite_ms: float
    correction_ms: float
    new_candidates: int
    rewrite: dict | None
    error: str | None
    input_tokens: int = 0
    output_tokens: int = 0

    def triggered(self, signal: str, threshold: float) -> bool:
        return self.confidence[signal] < threshold

    def pids(self, signal: str, threshold: float) -> list[int]:
        # 改写失败的问题退回第一遍结果（corrected_pids 本来就等于 base_pids）。
        return self.corrected_pids if self.triggered(signal, threshold) else self.base_pids

    def latency(self, signal: str, threshold: float) -> float:
        if self.triggered(signal, threshold):
            return self.first_ms + self.rewrite_ms + self.correction_ms
        return self.first_ms


def collect(corrective: CorrectiveRetriever, questions: Sequence[Question], label: str) -> list[Record]:
    """对每个问题：计时跑第一遍，再（不管置信度）调改写器并算出纠错后的结果。"""
    for question in questions[:3]:  # 预热，不计时
        corrective.first_pass(question.text)
    rewriter = corrective.rewriter
    records: list[Record] = []
    started = time.perf_counter()
    for n, question in enumerate(questions, start=1):
        t0 = time.perf_counter()
        first = corrective.first_pass(question.text)
        first_ms = (time.perf_counter() - t0) * 1000.0
        base_pids = unique_pids(first)[:10]
        scores = {signal: confidence(first, signal) for signal in SIGNALS}
        rewrite, error = None, None
        rewrite_ms = correction_ms = 0.0
        new = 0
        corrected_pids = base_pids
        t1 = time.perf_counter()
        try:
            result = rewriter.rewrite(question.text)
        except RewriteError as exc:
            error = f"{exc.kind}: {exc}"
            rewrite_ms = (time.perf_counter() - t1) * 1000.0
        else:
            rewrite_ms = result.latency_ms or (time.perf_counter() - t1) * 1000.0
            rewrite = {"keyword_query": result.keyword_query, "hypothetical_passage": result.hypothetical_passage}
            t2 = time.perf_counter()
            hits, new = corrective.correct(question.text, first, result, top_k=10)
            correction_ms = (time.perf_counter() - t2) * 1000.0
            corrected_pids = unique_pids(hits)[:10]
        tokens = rewriter.tokens(question.text) if isinstance(rewriter, CachedRewriter) else (0, 0)
        records.append(
            Record(
                qid=question.qid,
                question=question.text,
                gold_pid=question.gold_pid,
                base_pids=base_pids,
                corrected_pids=corrected_pids,
                confidence=scores,
                first_ms=first_ms,
                rewrite_ms=rewrite_ms,
                correction_ms=correction_ms,
                new_candidates=new,
                rewrite=rewrite,
                error=error,
                input_tokens=tokens[0],
                output_tokens=tokens[1],
            )
        )
        if n % 50 == 0 or n == len(questions):
            print(f"[{label}] {n}/{len(questions)} ({time.perf_counter() - started:.0f}s)", flush=True)
    return records


def tune(records: Sequence[Record]) -> dict:
    """在调参集上为每种信号选阈值，再选整体 MRR@10 更高的那种信号。"""
    base = [reciprocal_rank(r.base_pids, r.gold_pid, 10) for r in records]
    corrected = [reciprocal_rank(r.corrected_pids, r.gold_pid, 10) for r in records]
    per_signal = {}
    for signal in SIGNALS:
        threshold, table = pick_threshold([r.confidence[signal] for r in records], base, corrected)
        best = next(row for row in table if row["threshold"] == threshold)
        per_signal[signal] = {"threshold": threshold, "mrr@10": best["score"], "trigger_rate": best["trigger_rate"], "table": table}
    signal = max(SIGNALS, key=lambda s: (round(per_signal[s]["mrr@10"], 12), -per_signal[s]["trigger_rate"]))
    return {
        "signal": signal,
        "threshold": per_signal[signal]["threshold"],
        "baseline_mrr@10": mean(base),
        "always_mrr@10": mean(corrected),
        "per_signal": per_signal,
    }


def summarize(records: Sequence[Record], signal: str, threshold: float) -> dict:
    """复用 evaluate.summarize_retrieval 算 Recall@k（含 Wilson 区间）、MRR@10 和延迟。"""
    if not records:
        return {"questions": 0}
    questions = [Question(r.qid, r.question, (), r.gold_pid) for r in records]
    runs = [QueryRun(pids=r.pids(signal, threshold), latency_ms=r.latency(signal, threshold), hits=[]) for r in records]
    summary = summarize_retrieval(questions, runs)
    triggered = [r for r in records if r.triggered(signal, threshold)]
    summary["trigger_rate"] = len(triggered) / len(records)
    summary["triggered"] = len(triggered)
    summary["extra_ms_when_triggered"] = mean([r.rewrite_ms + r.correction_ms for r in triggered]) if triggered else 0.0
    summary["input_tokens"] = sum(r.input_tokens for r in triggered)
    summary["output_tokens"] = sum(r.output_tokens for r in triggered)
    return summary


def rank_changes(records: Sequence[Record], signal: str, threshold: float) -> dict:
    """逐题看标准段落的名次是变好了、变差了还是没变（前 10 名以外记为 11）。"""
    def rank(pids: list[int], gold: int) -> int:
        return pids.index(gold) + 1 if gold in pids[:10] else 11

    better = worse = 0
    top1_fixed = top1_broken = 0
    for r in records:
        before, after = rank(r.base_pids, r.gold_pid), rank(r.pids(signal, threshold), r.gold_pid)
        better += after < before
        worse += after > before
        top1_fixed += before != 1 and after == 1
        top1_broken += before == 1 and after != 1
    return {"better": better, "worse": worse, "top1_fixed": top1_fixed, "top1_broken": top1_broken}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = PRICE_PER_MTOK.get(model)
    if price is None:
        return None
    return input_tokens / 1e6 * price[0] + output_tokens / 1e6 * price[1]


def _fmt_threshold(value: float) -> str:
    if value == math.inf:
        return "+inf（总是触发）"
    if value == -math.inf:
        return "-inf（从不触发）"
    return f"{value:.3f}"


def render_markdown(report: dict) -> str:
    cfg, tuned = report["config"], report["tuning"]
    lines = [
        f"# 纠错式检索评测：{cfg['name']}",
        "",
        f"命令：`{report['command']}`",
        "",
        f"评测集 {cfg['questions']} 个问题（种子 {cfg['seed']}，偏移 {cfg['offset']}），"
        f"调参集 {cfg['tune_questions']} 个问题（种子 {cfg['seed']}，偏移 {cfg['tune_offset']}），两批不重叠。",
        f"第一遍检索：混合 + 重排（重排前 {cfg['rerank_depth']} 个）。改写器 {cfg['rewriter']}，"
        f"纠错时三路结果 RRF 融合后取前 {cfg['pool_size']} 个块，用原问题重排。",
        "",
        "## 阈值（只在调参集上选）",
        "",
        f"选中的信号：**{tuned['signal']}**，阈值 **{_fmt_threshold(tuned['threshold'])}**。"
        f"调参集上 MRR@10：不纠错 {tuned['baseline_mrr@10']:.3f}，总是纠错 {tuned['always_mrr@10']:.3f}。",
        "",
        "| 信号 | 选中的阈值 | 调参集 MRR@10 | 调参集触发率 |",
        "| --- | --- | --- | --- |",
    ]
    for signal, row in tuned["per_signal"].items():
        lines.append(f"| {signal} | {_fmt_threshold(row['threshold'])} | {row['mrr@10']:.3f} | {row['trigger_rate']:.3f} |")

    for title, key in (("评测集：全部问题", "all"), ("评测集：难题子集（基线第一名不是标准段落）", "hard"), ("评测集：其余问题（基线第一名正确）", "easy")):
        block = report["eval"][key]
        n = next(iter(block.values()))["questions"]
        lines += [
            "",
            f"## {title}（{n} 个问题）",
            "",
            "| 系统 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | 触发率 | 平均延迟 ms | P95 ms |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        if n == 0:
            continue
        for name, row in block.items():
            lat = row["latency_ms"]
            lines.append(
                f"| {name} | {row['recall@1']:.3f} | {row['recall@5']:.3f} | {row['recall@10']:.3f} | "
                f"{row['mrr@10']:.3f} | {row['trigger_rate']:.3f} | {lat['mean']:.0f} | {lat['p95']:.0f} |"
            )
        lines += ["", "Recall@k 的 95% Wilson 置信区间：", ""]
        for name, row in block.items():
            parts = [f"R@{k} [{row[f'recall@{k}_ci95'][0]:.3f}, {row[f'recall@{k}_ci95'][1]:.3f}]" for k in CUTOFFS]
            lines.append(f"- {name}：" + "，".join(parts))

    lines += ["", "## 逐题变化（和基线比，标准段落的名次）", "", "| 系统 | 变好 | 变差 | 第一名由错变对 | 第一名由对变错 |", "| --- | --- | --- | --- | --- |"]
    for name, row in report["eval"]["changes"].items():
        lines.append(f"| {name} | {row['better']} | {row['worse']} | {row['top1_fixed']} | {row['top1_broken']} |")

    diag = report["eval"]["trigger_diagnostics"]
    lines += [
        "",
        "## 置信度信号能不能认出难题",
        "",
        f"按选中的阈值：难题里被触发的比例 {diag['hard_trigger_rate']:.3f}，其余问题里被触发的比例 {diag['easy_trigger_rate']:.3f}。"
        f"被触发的问题里难题占 {diag['precision']:.3f}。",
        f"用 {tuned['signal']} 信号区分难题和其余问题的 AUROC：{diag['auroc']:.3f}（0.5 等于瞎猜）。",
        "",
        "## 延迟和 API 用量",
        "",
    ]
    usage = report["usage"]
    lines += [
        f"- 触发纠错的问题平均多花 {usage['mean_rewrite_ms'] + usage['mean_correction_ms']:.0f} ms"
        f"（其中等改写 {usage['mean_rewrite_ms']:.0f} ms，再检索 + 重排 {usage['mean_correction_ms']:.0f} ms）。",
        f"- 本次评测为调参集和评测集的每个问题都调用了改写器：共 {usage['rewrites']} 次改写，"
        f"输入 {usage['input_tokens']:,} token，输出 {usage['output_tokens']:,} token（输出包含思考 token），"
        f"估算 {usage['cost_usd_text']}。本次运行新发起的 API 调用 {usage['new_calls']} 次，其余来自缓存。",
        f"- 只在被触发时调用（上线时的用法）：评测集上 {report['eval']['all'][CORRECTIVE]['triggered']} 次，"
        f"输入 {report['eval']['all'][CORRECTIVE]['input_tokens']:,} / 输出 {report['eval']['all'][CORRECTIVE]['output_tokens']:,} token。",
        f"- 改写失败（退回第一遍结果）：{usage['errors']} 次。",
    ]
    return "\n".join(lines) + "\n"


def auroc(scores_positive: Sequence[float], scores_negative: Sequence[float]) -> float:
    """置信度越低越像难题：随机取一道难题和一道其余题，难题置信度更低的概率。"""
    if not scores_positive or not scores_negative:
        return float("nan")
    wins = 0.0
    for p in scores_positive:
        for q in scores_negative:
            wins += 1.0 if p < q else 0.5 if p == q else 0.0
    return wins / (len(scores_positive) * len(scores_negative))


def build_report(tune_records: Sequence[Record], eval_records: Sequence[Record], rewriter_usage: dict) -> dict:
    tuned = tune(tune_records)
    signal, threshold = tuned["signal"], tuned["threshold"]
    systems = {
        BASELINE: (signal, -math.inf),
        CORRECTIVE: (signal, threshold),
        ALWAYS: (signal, math.inf),
    }
    hard = [r for r in eval_records if r.base_pids[:1] != [r.gold_pid]]
    easy = [r for r in eval_records if r.base_pids[:1] == [r.gold_pid]]
    out: dict = {}
    for key, subset in (("all", eval_records), ("hard", hard), ("easy", easy)):
        out[key] = {name: summarize(subset, *args) for name, args in systems.items()}
    out["changes"] = {name: rank_changes(eval_records, *args) for name, args in systems.items() if name != BASELINE}
    hard_trig = [r.triggered(signal, threshold) for r in hard]
    easy_trig = [r.triggered(signal, threshold) for r in easy]
    n_trig = sum(hard_trig) + sum(easy_trig)
    out["trigger_diagnostics"] = {
        "hard_trigger_rate": mean([float(t) for t in hard_trig]),
        "easy_trigger_rate": mean([float(t) for t in easy_trig]),
        "precision": sum(hard_trig) / n_trig if n_trig else 0.0,
        "auroc": auroc([r.confidence[signal] for r in hard], [r.confidence[signal] for r in easy]),
    }
    used = [r for r in list(tune_records) + list(eval_records) if r.rewrite is not None]
    usage = {
        "rewrites": len(used),
        "errors": sum(r.error is not None for r in list(tune_records) + list(eval_records)),
        "input_tokens": sum(r.input_tokens for r in used),
        "output_tokens": sum(r.output_tokens for r in used),
        "mean_rewrite_ms": mean([r.rewrite_ms for r in used]),
        "mean_correction_ms": mean([r.correction_ms for r in used]),
        **rewriter_usage,
    }
    return {"tuning": tuned, "eval": out, "usage": usage}


def diagnose(name: str, index: str) -> str:
    """离线诊断（不调 API）：读评测明细和改写缓存，回答“纠错为什么没起作用”。

    1. 只用原问题 / 关键词改写 / 假想段落做第一阶段混合检索（不重排），各自的命中率；
    2. 难题（基线第一名错）里，标准段落原本就在第一遍的 20 个候选里的有几题——
       这些题错在重排排序，用原问题重排的纠错检索按设计改变不了它们。
    """
    rows = [json.loads(line) for line in (config.RESULTS_DIR / f"{name}.questions.jsonl").open(encoding="utf-8")]
    rows = [row for row in rows if row["split"] == "eval"]
    cache = CachedRewriter(ScriptedRewriter(fail=True), CACHE_DIR / f"rewrites-{REWRITE_MODEL}.jsonl")
    retriever = load_pipeline(config.INDEX_DIR / index, with_reranker=False).retriever
    depth = config.RERANK_DEPTH
    hits = {"原问题": [0, 0, 0], "关键词改写": [0, 0, 0], "假想段落（HyDE）": [0, 0, 0]}
    hard = in_pool = rescued_pool = neither = 0
    for row in rows:
        rewrite = cache.entries[row["question"]]
        queries = {
            "原问题": row["question"],
            "关键词改写": rewrite["keyword_query"],
            "假想段落（HyDE）": rewrite["hypothetical_passage"],
        }
        gold = row["gold_pid"]
        pids = {key: unique_pids(retriever.retrieve(q, top_k=depth, mode="hybrid")) for key, q in queries.items()}
        for key, ranked in pids.items():
            for slot, k in enumerate((1, 5, depth)):
                hits[key][slot] += gold in ranked[:k]
        if row["base_pids"][:1] != [gold]:
            hard += 1
            first = gold in pids["原问题"]
            found = gold in pids["关键词改写"] or gold in pids["假想段落（HyDE）"]
            in_pool += first
            rescued_pool += (not first) and found
            neither += (not first) and not found
    n = len(rows)
    lines = [
        f"# 纠错检索诊断：{name}",
        "",
        f"命令：`uv run python -m ragqa.eval_agentic --diagnose --name {name}`（只读缓存，不调 API）",
        "",
        f"## 只做第一阶段混合检索（不重排）时，各种查询的命中率（评测集 {n} 题）",
        "",
        f"| 查询 | Recall@1 | Recall@5 | Recall@{depth} |",
        "| --- | --- | --- | --- |",
    ]
    for key, (r1, r5, rd) in hits.items():
        lines.append(f"| {key} | {r1 / n:.3f} | {r5 / n:.3f} | {rd / n:.3f} |")
    lines += [
        "",
        f"## 难题（基线第一名错，{hard} 题）里标准段落在哪",
        "",
        f"- 本来就在第一遍的前 {depth} 个候选里：{in_pool} 题（错在重排的先后顺序）",
        f"- 第一遍没找到、改写后的检索找到了：{rescued_pool} 题",
        f"- 两边都没找到：{neither} 题",
    ]
    text = "\n".join(lines) + "\n"
    (config.RESULTS_DIR / f"{name}.diagnosis.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate corrective (rewrite-and-retry) retrieval.")
    parser.add_argument("--sample", type=int, default=500, help="evaluation questions (offset --offset)")
    parser.add_argument("--tune-sample", type=int, default=500, help="questions used to pick the threshold")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--tune-offset", type=int, default=2000)
    parser.add_argument("--pool-size", type=int, default=30)
    parser.add_argument("--index", default="paragraph")
    parser.add_argument("--name", default="agentic-500")
    parser.add_argument("--dry-run", action="store_true", help="identity rewrites, no API calls")
    parser.add_argument("--workers", type=int, default=4, help="concurrent rewrite calls while prefetching")
    parser.add_argument("--diagnose", action="store_true", help="offline diagnosis of an earlier run (no API calls)")
    parser.add_argument("--no-cache", action="store_true", help="do not read or write the rewrite cache")
    args = parser.parse_args()
    if args.diagnose:
        print(diagnose(args.name, args.index))
        return

    if args.offset < args.tune_offset < args.offset + args.sample:
        raise SystemExit("tuning and evaluation questions overlap; change --tune-offset")
    _, all_questions = load_squad(config.SQUAD_PATH)
    eval_qs = sample_questions(all_questions, args.sample, seed=args.seed, offset=args.offset)
    tune_qs = sample_questions(all_questions, args.tune_sample, seed=args.seed, offset=args.tune_offset)
    assert not {q.qid for q in eval_qs} & {q.qid for q in tune_qs}, "tuning and evaluation questions overlap"

    pipeline = load_pipeline(config.INDEX_DIR / args.index, with_reranker=True)
    retriever = pipeline.retriever
    if retriever.reranker is None:
        raise SystemExit("reranker model not found locally; corrective retrieval needs it")

    inner: QueryRewriter = ScriptedRewriter() if args.dry_run else ClaudeRewriter()
    model = getattr(inner, "model", "scripted")
    cache = None if (args.no_cache or args.dry_run) else CACHE_DIR / f"rewrites-{model}.jsonl"
    rewriter = CachedRewriter(inner, cache)
    # 阈值在 collect 里用不到（每题都算两种结果），这里随便给一个。
    corrective = CorrectiveRetriever(retriever, rewriter, threshold=0.0, pool_size=args.pool_size)

    rewriter.prefetch([q.text for q in tune_qs + eval_qs], args.workers)
    tune_records = collect(corrective, tune_qs, "tune")
    eval_records = collect(corrective, eval_qs, "eval")

    rewriter_usage = {"new_calls": rewriter.new_calls, "this_run_api_usage": dict(getattr(inner, "usage", {}))}
    report = build_report(tune_records, eval_records, rewriter_usage)
    usage = report["usage"]
    cost = cost_usd(model, usage["input_tokens"], usage["output_tokens"])
    usage["model"] = model
    usage["cost_usd"] = cost
    usage["cost_usd_text"] = (
        f"约 {cost:.4f} 美元（按 Haiku 5.5 公布价：输入 0.10、输出 0.50 美元 / 百万 token）" if cost is not None else "（未知模型价格，没有估算）"
    )
    report = {
        "command": ("uv run --env-file .env python -m ragqa.eval_agentic " + " ".join(sys.argv[1:])).strip(),
        "config": {
            "name": args.name,
            "questions": len(eval_qs),
            "tune_questions": len(tune_qs),
            "seed": args.seed,
            "offset": args.offset,
            "tune_offset": args.tune_offset,
            "index": args.index,
            "rerank_depth": retriever.rerank_depth,
            "pool_size": args.pool_size,
            "rrf_k": retriever.rrf_k,
            "rewriter": rewriter.name,
            "rewriter_effort": getattr(inner, "effort", None),
            "reranker": retriever.reranker.name,
            "embedder": retriever.embedder.name,
        },
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count()},
        **report,
    }
    # 阈值表很长，JSON 里只留触发率每变化约 5% 的一行
    for row in report["tuning"]["per_signal"].values():
        table = row.pop("table")
        kept, last = [], -1.0
        for entry in table:
            if entry["trigger_rate"] - last >= 0.05 or entry["threshold"] in (row["threshold"], math.inf):
                kept.append(entry)
                last = entry["trigger_rate"]
        row["table"] = kept

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / f"{args.name}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (config.RESULTS_DIR / f"{args.name}.md").write_text(render_markdown(report), encoding="utf-8")
    with (config.RESULTS_DIR / f"{args.name}.questions.jsonl").open("w", encoding="utf-8") as handle:
        for split, records in (("tune", tune_records), ("eval", eval_records)):
            for r in records:
                handle.write(json.dumps({"split": split, **r.__dict__}, ensure_ascii=False, default=str) + "\n")

    all_rows = report["eval"]["all"]
    for name, row in all_rows.items():
        print(f"{name:24} R@1={row['recall@1']:.3f} R@5={row['recall@5']:.3f} MRR@10={row['mrr@10']:.3f} trigger={row['trigger_rate']:.3f}")
    print(f"signal={report['tuning']['signal']} threshold={report['tuning']['threshold']}")
    print(f"usage: {usage['rewrites']} rewrites, in={usage['input_tokens']} out={usage['output_tokens']}, {usage['cost_usd_text']}")
    print(f"wrote {config.RESULTS_DIR / (args.name + '.md')}")


if __name__ == "__main__":
    main()
