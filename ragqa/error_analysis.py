"""错误分析：BM25 和向量检索各自在哪些问题上赢了对方，混合检索救回了多少。

    uv run python -m ragqa.error_analysis --k 5 --examples 4

读 evaluate 写下的 results/eval.questions.jsonl，不重新跑检索。输出 results/error_analysis.md。
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence

from ragqa import config
from ragqa.data import Passage, load_squad
from ragqa.metrics import mean
from ragqa.tokenizer import Tokenizer

TOKENIZER = Tokenizer()


def bucket_of(row: dict, k: int) -> str:
    """按“标准段落在不在前 k 个里”把问题分成四类。"""
    bm25_hit = row["gold_pid"] in row["systems"]["bm25"][:k]
    dense_hit = row["gold_pid"] in row["systems"]["dense"][:k]
    if bm25_hit and dense_hit:
        return "both"
    if bm25_hit:
        return "bm25_only"
    if dense_hit:
        return "dense_only"
    return "neither"


def missing_terms(question: str, passage_text: str) -> list[str]:
    """问题里的实词（去停用词、词干化之后）有哪些没出现在段落里。BM25 靠的就是这些词。"""
    passage_terms = set(TOKENIZER(passage_text))
    return [term for term in dict.fromkeys(TOKENIZER(question)) if term not in passage_terms]


def lexical_overlap(question: str, passage_text: str) -> float:
    terms = list(dict.fromkeys(TOKENIZER(question)))
    if not terms:
        return 0.0
    return 1.0 - len(missing_terms(question, passage_text)) / len(terms)


def rank_text(pids: Sequence[int], gold_pid: int) -> str:
    return f"第 {pids.index(gold_pid) + 1} 名" if gold_pid in pids else f"前 {len(pids)} 名之外"


def snippet(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def describe(row: dict, passages: Sequence[Passage]) -> list[str]:
    gold = passages[row["gold_pid"]]
    lines = [
        f"- **问题**：{row['question']}",
        f"  - 标准段落（{gold.title}）：{snippet(gold.text, 220)}",
        f"  - 问题里没出现在标准段落中的词：{missing_terms(row['question'], gold.text) or '无'}",
    ]
    for system in ("bm25", "dense"):
        pids = row["systems"][system]
        line = f"  - {system}：标准段落排{rank_text(pids, gold.pid)}"
        if pids and pids[0] != gold.pid:
            top = passages[pids[0]]
            line += f"；它排第 1 的是（{top.title}）：{snippet(top.text, 140)}"
        lines.append(line)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Where BM25 beats dense retrieval and the reverse.")
    parser.add_argument("--name", default="eval", help="which evaluation run to read (results/<name>.questions.jsonl)")
    parser.add_argument("--k", type=int, default=5, help="cutoff: a system 'finds' the passage if it is in its top k")
    parser.add_argument("--examples", type=int, default=4, help="examples to print per bucket")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    source = config.RESULTS_DIR / f"{args.name}.questions.jsonl"
    with source.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows or not {"bm25", "dense"} <= set(rows[0]["systems"]):
        raise SystemExit(f"{source} must contain both the bm25 and the dense system")
    passages, _ = load_squad(config.SQUAD_PATH)

    buckets: dict[str, list[dict]] = {"both": [], "bm25_only": [], "dense_only": [], "neither": []}
    for row in rows:
        buckets[bucket_of(row, args.k)].append(row)
    labels = {
        "both": "两者都找到",
        "bm25_only": "只有 BM25 找到（BM25 赢）",
        "dense_only": "只有向量检索找到（向量赢）",
        "neither": "两者都没找到",
    }
    has_hybrid = "hybrid" in rows[0]["systems"]

    lines = [
        f"# 错误分析：BM25 对比向量检索（前 {args.k} 名）",
        "",
        f"命令：`uv run python -m ragqa.error_analysis --name {args.name} --k {args.k} "
        f"--examples {args.examples} --seed {args.seed}`",
        "",
        f"数据来自 `results/{args.name}.questions.jsonl`，共 {len(rows)} 个问题。",
        "“词面重合度”是问题里的实词（去停用词、词干化后）出现在标准段落里的比例，按问题取平均。",
        "",
        f"| 类别 | 问题数 | 占比 | 平均词面重合度 | 混合检索前 {args.k} 名找到的比例 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, label in labels.items():
        group = buckets[key]
        overlap = mean([lexical_overlap(r["question"], passages[r["gold_pid"]].text) for r in group])
        rescued = (
            f"{mean([float(r['gold_pid'] in r['systems']['hybrid'][: args.k]) for r in group]):.3f}"
            if has_hybrid and group
            else "-"
        )
        lines.append(f"| {label} | {len(group)} | {len(group) / len(rows):.3f} | {overlap:.3f} | {rescued} |")

    rng = random.Random(args.seed)
    for key in ("bm25_only", "dense_only"):
        group = buckets[key]
        lines += ["", f"## {labels[key]}：{len(group)} 个问题里随机抽 {min(args.examples, len(group))} 个", ""]
        for row in rng.sample(group, min(args.examples, len(group))):
            lines += describe(row, passages)
    lines += ["", "问题和段落摘自 SQuAD v1.1（CC BY-SA 4.0）。", ""]

    out = config.RESULTS_DIR / "error_analysis.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    for key, label in labels.items():
        print(f"{label:28} {len(buckets[key])}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
