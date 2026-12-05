"""参数敏感性：在一批“调参用”的问题上，一次只改一个参数，看指标怎么变。

    uv run python -m ragqa.tune

调参用的问题取自同一个打乱顺序里的第 2000 到 2999 个，
和报最终数字用的前 2000 个不重叠，所以在这里比较参数不会污染最终结果。
输出 results/tuning.json 和 results/tuning.md。
"""

from __future__ import annotations

import argparse
import json
import random
import sys

from ragqa import config
from ragqa.bm25 import BM25Index
from ragqa.data import load_squad, sample_questions
from ragqa.embed import BGE_QUERY_PREFIX
from ragqa.evaluate import evaluate_answers, run_system, summarize_retrieval
from ragqa.generate import ContextPassage, ExtractiveGenerator
from ragqa.pipeline import load_pipeline, to_context
from ragqa.tokenizer import Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="One-at-a-time parameter sweeps on held-out tuning questions.")
    parser.add_argument("--sample", type=int, default=1000)
    parser.add_argument("--offset", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rerank-questions", type=int, default=200, help="questions used for the rerank-depth sweep")
    args = parser.parse_args()

    passages, all_questions = load_squad(config.SQUAD_PATH)
    questions = sample_questions(all_questions, args.sample, seed=args.seed, offset=args.offset)
    retriever = load_pipeline().retriever
    texts = [chunk.text for chunk in retriever.chunks]
    rows: list[dict] = []

    def measure(group: str, setting: str, mode: str, rerank: bool = False, subset: int | None = None) -> None:
        used = questions[:subset] if subset else questions
        summary = summarize_retrieval(used, run_system(retriever, used, mode, rerank))
        rows.append({"group": group, "setting": setting, **summary})
        print(f"{group:16} {setting:28} R@1={summary['recall@1']:.3f} MRR@10={summary['mrr@10']:.3f}")

    # 1. BM25 的 k1 和 b。倒排表里存的是原始词频，改参数不用重建索引。
    for b in (0.0, 0.25, 0.5, 0.75, 1.0):
        retriever.bm25.k1, retriever.bm25.b = config.BM25_K1, b
        measure("bm25 b", f"k1={config.BM25_K1} b={b}", "bm25")
    for k1 in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        retriever.bm25.k1, retriever.bm25.b = k1, config.BM25_B
        measure("bm25 k1", f"k1={k1} b={config.BM25_B}", "bm25")
    retriever.bm25.k1, retriever.bm25.b = config.BM25_K1, config.BM25_B

    # 2. 分词选项：去不去停用词、做不做复数词干化。分词变了，倒排表要重建。
    default_bm25 = retriever.bm25
    for stop in (True, False):
        for stem in (True, False):
            retriever.bm25 = BM25Index.build(texts, Tokenizer(remove_stopwords=stop, stem=stem))
            measure("tokenizer", f"stopwords_removed={stop} stem={stem}", "bm25")
    retriever.bm25 = default_bm25

    # 3. 向量检索：查询前面加不加 BGE 的检索指令。
    for label, prefix in (("with query prefix", BGE_QUERY_PREFIX), ("no query prefix", "")):
        retriever.embedder.query_prefix = prefix
        measure("dense prefix", label, "dense")
    retriever.embedder.query_prefix = BGE_QUERY_PREFIX

    # 4. RRF 的常数 k。
    for k in (1, 5, 10, 20, 60, 200):
        retriever.rrf_k = k
        measure("rrf k", f"k={k}", "hybrid")
    retriever.rrf_k = config.RRF_K

    # 5. 重排看多少个候选：越多越准也越慢。重排很慢，只用前一部分问题。
    if retriever.reranker is not None:
        for depth in (10, 20, 50):
            retriever.rerank_depth = depth
            measure("rerank depth", f"depth={depth}", "hybrid", rerank=True, subset=args.rerank_questions)
        retriever.rerank_depth = config.RERANK_DEPTH

    # 6. 抽取式基线：拒答阈值。标准段落一定含答案，在它上面拒答就是误拒；
    #    换成别的文章里随机一段，本该拒答。两边一起看才知道阈值的代价。
    answer_rows: list[dict] = []
    rng = random.Random(args.seed)
    gold = [[ContextPassage(1, passages[q.gold_pid].title, passages[q.gold_pid].text)] for q in questions]
    unrelated = []
    for q in questions:
        other = rng.choice([p for p in passages if p.title != passages[q.gold_pid].title])
        unrelated.append([ContextPassage(1, other.title, other.text)])
    for threshold in (0.0, 0.1, 0.2, 0.3):
        generator = ExtractiveGenerator(min_coverage=threshold)
        on_gold = evaluate_answers(generator, questions, gold)
        on_unrelated = evaluate_answers(generator, questions, unrelated)
        answer_rows.append(
            {"setting": f"min_coverage={threshold}", "context": "gold paragraph", **on_gold,
             "refused_on_unrelated": on_unrelated["refused"]}
        )
    # 给生成器几个段落、要不要按名次打折。
    hybrid_runs = run_system(retriever, questions, "hybrid", False)
    for top_k in (1, 3, 5):
        contexts = [to_context(run.hits[:top_k]) for run in hybrid_runs]
        for decay in (0.0, 0.1, 0.3):
            result = evaluate_answers(ExtractiveGenerator(rank_decay=decay), questions, contexts)
            answer_rows.append({"setting": f"top_k={top_k} rank_decay={decay}", "context": "hybrid", **result})
    for row in answer_rows:
        print(f"{row['setting']:28} {row['context']:15} EM={row['em']:.3f} F1={row['f1']:.3f} refused={row['refused']:.3f}")

    report = {
        "command": ("uv run python -m ragqa.tune " + " ".join(sys.argv[1:])).strip(),
        "questions": len(questions), "offset": args.offset, "seed": args.seed,
        "retrieval": rows, "answers": answer_rows,
    }
    lines = [
        "# 参数敏感性", "", f"命令：`{report['command']}`", "",
        f"问题：打乱顺序（种子 {args.seed}）里的第 {args.offset} 到 {args.offset + len(questions) - 1} 个，"
        "和最终评测用的问题不重叠。每次只改一个参数，其余用默认值。", "",
        "| 组 | 设置 | 问题数 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | 平均延迟 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['group']} | {row['setting']} | {row['questions']} | {row['recall@1']:.3f} | {row['recall@5']:.3f} | "
            f"{row['recall@10']:.3f} | {row['mrr@10']:.3f} | {row['latency_ms']['mean']:.1f} |"
        )
    lines += ["", "## 抽取式基线", "", "| 设置 | 段落来源 | EM | F1 | 拒答率 | 无关段落上的拒答率 |", "| --- | --- | --- | --- | --- | --- |"]
    for row in answer_rows:
        unrelated_rate = f"{row['refused_on_unrelated']:.3f}" if "refused_on_unrelated" in row else "-"
        lines.append(
            f"| {row['setting']} | {row['context']} | {row['em']:.3f} | {row['f1']:.3f} | {row['refused']:.3f} | {unrelated_rate} |"
        )
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "tuning.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (config.RESULTS_DIR / "tuning.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {config.RESULTS_DIR / 'tuning.md'}")


if __name__ == "__main__":
    main()
