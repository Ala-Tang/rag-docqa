"""评测：在固定种子抽出的一批问题上，比较几种检索方式，并给抽取式基线算 EM / F1。

    uv run python -m ragqa.evaluate --sample 2000 --seed 0

输出三个文件（--name 决定文件名前缀，默认 eval）：
    results/eval.json            汇总数字和运行配置
    results/eval.md              Markdown 表格
    results/eval.questions.jsonl 每个问题在每个系统下的前 10 个段落，供 error_analysis 使用
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass

from ragqa import config
from ragqa.data import Question, load_squad, sample_questions
from ragqa.generate import ContextPassage, ExtractiveGenerator, Generator
from ragqa.metrics import contains_answer, exact_match, mean, percentile, recall_at_k, reciprocal_rank, token_f1, wilson_interval
from ragqa.pipeline import load_pipeline, to_context
from ragqa.retriever import Hit, Mode, Retriever, unique_pids

# 系统名 -> (第一阶段的检索模式, 是否重排)
SYSTEMS: dict[str, tuple[Mode, bool]] = {
    "bm25": ("bm25", False),
    "dense": ("dense", False),
    "hybrid": ("hybrid", False),
    "hybrid+rerank": ("hybrid", True),
}
CUTOFFS = (1, 5, 10)


@dataclass(frozen=True)
class QueryRun:
    """一个问题在一个系统下的结果。"""

    pids: list[int]  # 排好序的段落编号（已按段落去重）
    latency_ms: float
    hits: list[Hit]


def run_system(
    retriever: Retriever, questions: Sequence[Question], mode: Mode, rerank: bool, top_k: int = 10, fetch_k: int = 10
) -> list[QueryRun]:
    """逐个问题检索并计时。问题是一个一个发的，和线上服务的用法一致，不做批处理。

    fetch_k 是实际取多少个块：用句子窗口切块时，一个段落会对应好几个块，
    要多取一些，按段落去重之后才够 top_k 个。
    """
    # 先跑几个不计时的查询：第一次推理要初始化线程池、分配内存，会明显偏慢。
    for question in questions[:3]:
        retriever.retrieve(question.text, top_k=fetch_k, mode=mode, rerank=rerank)
    runs: list[QueryRun] = []
    for question in questions:
        started = time.perf_counter()
        hits = retriever.retrieve(question.text, top_k=fetch_k, mode=mode, rerank=rerank)
        elapsed = (time.perf_counter() - started) * 1000.0
        runs.append(QueryRun(pids=unique_pids(hits)[:top_k], latency_ms=elapsed, hits=hits))
    return runs


def summarize_retrieval(questions: Sequence[Question], runs: Sequence[QueryRun]) -> dict:
    n = len(questions)
    summary: dict = {"questions": n}
    for k in CUTOFFS:
        hits = sum(recall_at_k(run.pids, q.gold_pid, k) for q, run in zip(questions, runs))
        low, high = wilson_interval(hits, n)
        summary[f"recall@{k}"] = hits / n
        summary[f"recall@{k}_ci95"] = [low, high]
    summary["mrr@10"] = mean([reciprocal_rank(run.pids, q.gold_pid, 10) for q, run in zip(questions, runs)])
    latencies = [run.latency_ms for run in runs]
    summary["latency_ms"] = {
        "mean": mean(latencies),
        "p50": percentile(latencies, 50),
        "p95": percentile(latencies, 95),
    }
    return summary


def evaluate_answers(
    generator: Generator, questions: Sequence[Question], contexts: Sequence[Sequence[ContextPassage]]
) -> dict:
    """EM 和 F1 按 SQuAD 的定义计算。拒答的问题预测为空串，按答错计分。"""
    em: list[float] = []
    f1: list[float] = []
    hit: list[float] = []
    refused = 0
    for question, passages in zip(questions, contexts):
        answer = generator.generate(question.text, passages)
        prediction = "" if answer.refused else answer.text
        refused += answer.refused
        em.append(exact_match(prediction, question.answers))
        f1.append(token_f1(prediction, question.answers))
        hit.append(contains_answer(prediction, question.answers))
    return {
        "em": mean(em),
        "f1": mean(f1),
        "contains": mean(hit),
        "contains_ci95": list(wilson_interval(sum(hit), len(questions))),
        "refused": refused / len(questions),
        "questions": len(questions),
    }


def render_markdown(report: dict) -> str:
    cfg = report["config"]
    lines = [
        f"# 评测结果：{cfg['name']}",
        "",
        f"命令：`{report['command']}`",
        "",
        f"问题数 {cfg['questions']}（共 {cfg['total_questions']} 个，种子 {cfg['seed']}，偏移 {cfg['offset']}），"
        f"候选段落 {cfg['passages']} 个，索引 {cfg['index']}（{cfg['chunks']} 个块）。",
        f"BM25 k1={cfg['bm25']['k1']} b={cfg['bm25']['b']}，RRF k={cfg['rrf_k']}，"
        f"每路取 {cfg['fusion_depth']} 个候选融合，重排前 {cfg['rerank_depth']} 个。",
        "",
        "## 检索",
        "",
        "| 系统 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | 平均延迟 ms | P50 ms | P95 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, row in report["retrieval"].items():
        latency = row["latency_ms"]
        lines.append(
            f"| {name} | {row['recall@1']:.3f} | {row['recall@5']:.3f} | {row['recall@10']:.3f} | "
            f"{row['mrr@10']:.3f} | {latency['mean']:.1f} | {latency['p50']:.1f} | {latency['p95']:.1f} |"
        )
    lines += ["", "Recall@k 的 95% Wilson 置信区间：", ""]
    for name, row in report["retrieval"].items():
        parts = [
            f"R@{k} [{row[f'recall@{k}_ci95'][0]:.3f}, {row[f'recall@{k}_ci95'][1]:.3f}]" for k in CUTOFFS
        ]
        lines.append(f"- {name}：" + "，".join(parts))
    if report.get("answers"):
        lines += [
            "",
            "## 抽取式基线的答案质量",
            "",
            f"每个问题给生成器前 {cfg['qa_top_k']} 个段落。EM / F1 按 SQuAD 官方定义计算，拒答按答错计。",
            "",
            "| 生成器 | 段落来源 | EM | F1 | 拒答率 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for row in report["answers"]:
            lines.append(
                f"| {row['generator']} | {row['context']} | {row['em']:.3f} | {row['f1']:.3f} | {row['refused']:.3f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and the extractive baseline on SQuAD dev.")
    parser.add_argument("--sample", type=int, default=2000, help="number of questions; 0 means all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0, help="skip this many questions of the shuffled order")
    parser.add_argument("--systems", default=",".join(SYSTEMS), help="comma-separated subset of: " + ", ".join(SYSTEMS))
    parser.add_argument("--index", default="paragraph", help="index folder name under data/index/")
    parser.add_argument("--qa-top-k", type=int, default=5, help="passages given to the answer generator")
    parser.add_argument("--skip-answers", action="store_true", help="retrieval metrics only")
    parser.add_argument("--name", default="eval", help="prefix of the output files in results/")
    parser.add_argument("--k1", type=float, help="override BM25 k1 for this run")
    parser.add_argument("--b", type=float, help="override BM25 b for this run")
    parser.add_argument("--rrf-k", type=int, help="override the RRF constant for this run")
    parser.add_argument("--claude", action="store_true", help="also evaluate the Claude generator (real API calls)")
    args = parser.parse_args()

    names =[name.strip() for name in args.systems.split(",") if name.strip()]
    unknown = [name for name in names if name not in SYSTEMS]
    if unknown:
        raise SystemExit(f"unknown systems: {unknown}")

    passages, all_questions = load_squad(config.SQUAD_PATH)
    questions = sample_questions(all_questions, args.sample, seed=args.seed, offset=args.offset)
    needs_reranker = any(SYSTEMS[name][1] for name in names)
    pipeline = load_pipeline(config.INDEX_DIR / args.index, with_reranker=needs_reranker)
    retriever = pipeline.retriever
    if needs_reranker and retriever.reranker is None:
        print("reranker model not found locally; skipping hybrid+rerank", file=sys.stderr)
        names = [name for name in names if not SYSTEMS[name][1]]
    # 用来对照“换一个参数值会怎样”，不改默认配置。实际用的值会记在结果文件的 config 里。
    if args.k1 is not None:
        retriever.bm25.k1 = args.k1
    if args.b is not None:
        retriever.bm25.b = args.b
    if args.rrf_k is not None:
        retriever.rrf_k = args.rrf_k
    # 一个段落被切成多个块时，多取几倍的块再按段落去重。
    chunks_per_passage = len(retriever.chunks) / len(passages)
    fetch_k = 10 if chunks_per_passage <= 1.0 else 30

    report: dict = {
        "command": ("uv run python -m ragqa.evaluate " + " ".join(sys.argv[1:])).strip(),
        "config": {
            "name": args.name,
            "questions": len(questions),
            "total_questions": len(all_questions),
            "seed": args.seed,
            "offset": args.offset,
            "passages": len(passages),
            "index": args.index,
            "chunks": len(retriever.chunks),
            "embedder": retriever.embedder.name,
            "reranker": retriever.reranker.name if retriever.reranker else None,
            "bm25": {"k1": retriever.bm25.k1, "b": retriever.bm25.b},
            "rrf_k": retriever.rrf_k,
            "fusion_depth": retriever.fusion_depth,
            "rerank_depth": retriever.rerank_depth,
            "qa_top_k": args.qa_top_k,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "retrieval": {},
        "answers": [],
    }

    all_runs: dict[str, list[QueryRun]] = {}
    for name in names:
        mode, rerank = SYSTEMS[name]
        started = time.perf_counter()
        all_runs[name] = run_system(retriever, questions, mode, rerank, top_k=10, fetch_k=fetch_k)
        report["retrieval"][name] = summarize_retrieval(questions, all_runs[name])
        row = report["retrieval"][name]
        print(
            f"{name:14} R@1={row['recall@1']:.3f} R@5={row['recall@5']:.3f} R@10={row['recall@10']:.3f} "
            f"MRR@10={row['mrr@10']:.3f} mean={row['latency_ms']['mean']:.1f}ms "
            f"({time.perf_counter() - started:.0f}s)"
        )

    if not args.skip_answers:
        span, sentence = ExtractiveGenerator(span=True), ExtractiveGenerator(span=False)
        for name in names:
            contexts = [to_context(run.hits[: args.qa_top_k]) for run in all_runs[name]]
            report["answers"].append(
                {"generator": span.name, "context": name, **evaluate_answers(span, questions, contexts)}
            )
        # 直接给标准段落：把“检索没找到”和“找到了但没抽对”这两种错误分开。
        gold = [[ContextPassage(1, passages[q.gold_pid].title, passages[q.gold_pid].text)] for q in questions]
        report["answers"].append(
            {"generator": span.name, "context": "标准段落（假设检索全对）", **evaluate_answers(span, questions, gold)}
        )
        report["answers"].append(
            {"generator": sentence.name, "context": "标准段落（假设检索全对）", **evaluate_answers(sentence, questions, gold)}
        )
        if args.claude:
            # 真实调用 Claude：只在最后一个系统的检索结果上跑，并记下用量，方便算钱。
            from ragqa.llm import ClaudeGenerator

            claude = ClaudeGenerator()
            name = names[-1]
            contexts = [to_context(run.hits[: args.qa_top_k]) for run in all_runs[name]]
            row = {"generator": "claude", "context": name, **evaluate_answers(claude, questions, contexts)}
            row["model"] = claude.model
            row["usage"] = dict(claude.usage)
            report["answers"].append(row)
            print(f"claude usage: {claude.usage}")
        for row in report["answers"]:
            print(f"{row['generator']:20} {row['context']:16} EM={row['em']:.3f} F1={row['f1']:.3f} contains={row['contains']:.3f} refused={row['refused']:.3f}")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / f"{args.name}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (config.RESULTS_DIR / f"{args.name}.md").write_text(render_markdown(report), encoding="utf-8")
    with (config.RESULTS_DIR / f"{args.name}.questions.jsonl").open("w", encoding="utf-8") as handle:
        for i, question in enumerate(questions):
            row = {
                "qid": question.qid,
                "question": question.text,
                "gold_pid": question.gold_pid,
                "systems": {name: all_runs[name][i].pids for name in names},
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {config.RESULTS_DIR / (args.name + '.md')}")


if __name__ == "__main__":
    main()
