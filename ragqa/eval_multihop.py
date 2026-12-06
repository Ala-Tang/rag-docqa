"""MultiHop-RAG 上的检索评测（不调 API）：四种检索方式能找回多少标准证据。

    uv run python -m ragqa.eval_multihop                  # 全部 2,255 个有答案的问题
    uv run python -m ragqa.eval_multihop --sample 100     # 每种题型抽一些，快速检查

一个多跳问题有 2 到 4 条证据，分布在不同文章里。所以不像 SQuAD 那样只问“标准段落在不在前 k 个”，
而是问“证据找回了几成”：
    文章召回@k   前 k 个块覆盖了几成证据文章
    全部文章@k   前 k 个块是否覆盖了全部证据文章（0 或 1；多跳问题要全部找到才能答对）
    原句召回@k   几成证据原句落在前 k 个块里（块和原句的字符区间有重叠就算）
    MRR@10       第一个证据块的倒数排名
k 数的是块，不是文章。null 问题没有证据，不参加检索评测。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence

from ragqa import config
from ragqa.chunking import Chunk
from ragqa.evaluate import SYSTEMS
from ragqa.metrics import mean, percentile, wilson_interval
from ragqa.multihop_data import (
    INDEX_NAME,
    QUESTION_TYPES,
    MultiHopQuery,
    load_articles,
    load_queries,
    stratified_sample,
)
from ragqa.retriever import Hit, Retriever

CUTOFFS = (5, 10, 20)


def evidence_scores(query: MultiHopQuery, hits: Sequence[Hit], k: int) -> dict[str, float]:
    """一个问题在前 k 个块上的几项证据指标。"""
    top: list[Chunk] = [hit.chunk for hit in hits[:k]]
    wanted = set(query.evidence_pids)
    found = wanted & {chunk.pid for chunk in top}
    facts = [
        any(chunk.pid == item.pid and item.start < chunk.end and chunk.start < item.end for chunk in top)
        for item in query.evidence
    ]
    return {
        "article_recall": len(found) / len(wanted) if wanted else 0.0,
        "all_articles": float(found == wanted and bool(wanted)),
        "fact_recall": mean([float(f) for f in facts]),
    }


def first_gold_rank(query: MultiHopQuery, hits: Sequence[Hit], k: int = 10) -> float:
    for rank, hit in enumerate(hits[:k], start=1):
        chunk = hit.chunk
        if any(chunk.pid == e.pid and e.start < chunk.end and chunk.start < e.end for e in query.evidence):
            return 1.0 / rank
    return 0.0


def summarize(queries: Sequence[MultiHopQuery], runs: Sequence[list[Hit]], latencies: Sequence[float]) -> dict:
    n = len(queries)
    out: dict = {"questions": n}
    for k in CUTOFFS:
        rows = [evidence_scores(q, hits, k) for q, hits in zip(queries, runs)]
        out[f"article_recall@{k}"] = mean([r["article_recall"] for r in rows])
        all_found = sum(r["all_articles"] for r in rows)
        out[f"all_articles@{k}"] = all_found / n if n else 0.0
        out[f"all_articles@{k}_ci95"] = list(wilson_interval(all_found, n))
        out[f"fact_recall@{k}"] = mean([r["fact_recall"] for r in rows])
    out["mrr@10"] = mean([first_gold_rank(q, hits) for q, hits in zip(queries, runs)])
    out["latency_ms"] = {"mean": mean(latencies), "p50": percentile(latencies, 50), "p95": percentile(latencies, 95)}
    return out


def run(retriever: Retriever, queries: Sequence[MultiHopQuery], name: str, depth: int = 20) -> tuple[list[list[Hit]], list[float]]:
    mode, rerank = SYSTEMS[name]
    for query in queries[:3]:  # 预热
        retriever.retrieve(query.text, top_k=depth, mode=mode, rerank=rerank)
    runs, latencies = [], []
    started = time.perf_counter()
    for i, query in enumerate(queries, start=1):
        t0 = time.perf_counter()
        runs.append(retriever.retrieve(query.text, top_k=depth, mode=mode, rerank=rerank))
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if i % 500 == 0:
            print(f"  [{name}] {i}/{len(queries)} ({time.perf_counter() - started:.0f}s)", flush=True)
    return runs, latencies


def render_markdown(report: dict) -> str:
    cfg = report["config"]
    lines = [
        "# MultiHop-RAG 检索评测（不调 API）",
        "",
        f"命令：`{report['command']}`",
        "",
        f"语料 {cfg['articles']} 篇新闻，切成 {cfg['chunks']} 个块（每块 {cfg['window']} 句、相邻块共用 {cfg['overlap']} 句，"
        f"块前加“来源 | 日期 | 标题”）。评测 {cfg['questions']} 个有证据的问题（null 问题没有证据，不参加）。",
        f"每个系统取前 20 个块；重排只看融合后的前 {cfg['rerank_depth']} 个，所以 hybrid+rerank 的 @20 和 hybrid 相同。",
        "",
        "| 系统 | 文章召回@5 | 文章召回@10 | 文章召回@20 | 全部文章@10 | 原句召回@10 | MRR@10 | 平均延迟 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, row in report["systems"].items():
        lines.append(
            f"| {name} | {row['article_recall@5']:.3f} | {row['article_recall@10']:.3f} | {row['article_recall@20']:.3f} | "
            f"{row['all_articles@10']:.3f} | {row['fact_recall@10']:.3f} | {row['mrr@10']:.3f} | {row['latency_ms']['mean']:.0f} |"
        )
    lines += ["", "“全部文章@k”的 95% Wilson 置信区间：", ""]
    for name, row in report["systems"].items():
        parts = [f"@{k} {row[f'all_articles@{k}']:.3f} [{row[f'all_articles@{k}_ci95'][0]:.3f}, {row[f'all_articles@{k}_ci95'][1]:.3f}]" for k in CUTOFFS]
        lines.append(f"- {name}：" + "，".join(parts))
    lines += ["", "## 按题型（文章召回@10 / 全部文章@10）", "", "| 系统 | " + " | ".join(report["by_type_names"]) + " |", "| --- |" + " --- |" * len(report["by_type_names"])]
    for name, per in report["by_type"].items():
        cells = [f"{per[t]['article_recall@10']:.3f} / {per[t]['all_articles@10']:.3f}（{per[t]['questions']}）" for t in report["by_type_names"]]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "延迟是在 CPU 上逐个问题测的，同一时间机器上可能还有其他评测进程，只适合横向比较。"]
    return "\n".join(lines) + "\n"


def main() -> None:
    from ragqa.pipeline import load_pipeline

    parser = argparse.ArgumentParser(description="Evidence recall of the four retrieval systems on MultiHop-RAG.")
    parser.add_argument("--sample", type=int, default=0, help="questions per type (0 = all answerable questions)")
    parser.add_argument("--systems", default=",".join(SYSTEMS))
    parser.add_argument("--name", default="multihop-retrieval")
    args = parser.parse_args()

    articles = load_articles()
    queries = [q for q in load_queries(articles) if q.qtype != "null_query"]
    if args.sample > 0:
        queries = [q for q in stratified_sample(queries, args.sample) if q.qtype != "null_query"]
    retriever = load_pipeline(config.INDEX_DIR / INDEX_NAME, with_reranker=True).retriever
    names = [n.strip() for n in args.systems.split(",") if n.strip()]
    if retriever.reranker is None:
        names = [n for n in names if not SYSTEMS[n][1]]

    report: dict = {
        "command": ("uv run python -m ragqa.eval_multihop " + " ".join(sys.argv[1:])).strip(),
        "config": {
            "articles": len(articles),
            "chunks": len(retriever.chunks),
            "window": 8,
            "overlap": 2,
            "questions": len(queries),
            "rerank_depth": retriever.rerank_depth,
            "fusion_depth": retriever.fusion_depth,
            "rrf_k": retriever.rrf_k,
            "embedder": retriever.embedder.name,
            "reranker": retriever.reranker.name if retriever.reranker else None,
        },
        "systems": {},
        "by_type": {},
        "by_type_names": [t for t in QUESTION_TYPES if t != "null_query"],
    }
    for name in names:
        started = time.perf_counter()
        runs, latencies = run(retriever, queries, name)
        report["systems"][name] = summarize(queries, runs, latencies)
        report["by_type"][name] = {
            t: summarize([q for q in queries if q.qtype == t], [r for q, r in zip(queries, runs) if q.qtype == t], [0.0])
            for t in report["by_type_names"]
        }
        row = report["systems"][name]
        print(f"{name:14} art@10={row['article_recall@10']:.3f} all@10={row['all_articles@10']:.3f} fact@10={row['fact_recall@10']:.3f} ({time.perf_counter() - started:.0f}s)", flush=True)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / f"{args.name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (config.RESULTS_DIR / f"{args.name}.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"wrote {config.RESULTS_DIR / (args.name + '.md')}")


if __name__ == "__main__":
    main()
