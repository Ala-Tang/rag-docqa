"""在真人数据 CANARD 上评测多轮对话检索：拿什么去检索效果最好。

    uv run --with pyarrow python -m ragqa.eval_canard --build-index          # 建语料和索引（不调用 API）
    uv run --with pyarrow --env-file .env python -m ragqa.eval_canard        # 评测

比较五种查询（检索统一用项目里的 hybrid，主表再加 rerank）：
(a) raw     这一轮的原话；
(b) concat  页面标题 + 小节标题 + 最近 3 轮问答 + 原话，直接拼接；
(c) haiku   Claude Haiku 结合页面、小节和最近 3 轮改写（真实 API，只在固定抽样上跑，结果缓存到磁盘）；
(d) human   CANARD 里人写的独立问题，真正的上限；
(e) title   零成本规则：页面标题 + 原话。

语料和标准答案的定义见 ragqa/canard_data.py。所有 API 结果和检索结果都缓存在 data/canard/ 下，
中断后重跑只补缺的部分。输出 results/canard.json、results/canard.md。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ragqa import config
from ragqa.canard_data import CANARD_PATH, CanardTurn, build_corpus, load_canard
from ragqa.conversation import (
    DEFAULT_MAX_HISTORY,
    ClaudeConversationRewriter,
    ConcatenationRewriter,
    RewriteError,
    estimate_cost_usd,
)
from ragqa.metrics import mean, normalize_answer, recall_at_k, reciprocal_rank, token_f1, wilson_interval
from ragqa.retriever import Retriever, unique_pids

INDEX_NAME = "canard"
CACHE_DIR = config.DATA_DIR / "canard"
REWRITE_CACHE = CACHE_DIR / "haiku_rewrites.jsonl"
USAGE_LOG = CACHE_DIR / "haiku_usage.json"
RUNS_DIR = CACHE_DIR / "runs"
VARIANTS = ("raw", "concat", "concat_q", "title", "topic", "haiku", "human")
FREE = ("raw", "concat", "concat_q", "title", "topic", "human")
# 重排在 CPU 上每个查询要一两秒（和别的任务抢 CPU 时更慢），只对这五种做。
RERANK_VARIANTS = ("raw", "concat", "title", "haiku", "human")
LABELS = {
    "raw": "(a) 原话",
    "concat": "(b) 标题+小节+最近 3 轮问答直接拼接",
    "concat_q": "(b') 同上，但只拼问题、不拼答案",
    "title": "(e) 规则：页面标题 + 原话",
    "topic": "(e') 规则：页面标题 + 小节标题 + 原话",
    "haiku": "(c) Claude Haiku 改写",
    "human": "(d) 人写的改写（上限）",
}
# 人写的改写和原话按词 F1 低于这个值，算“改写改动大”（原话缺的信息多）。
SUBSTANTIAL_F1 = 0.6


# ---- 查询 ----


def topic_of(turn: CanardTurn) -> str:
    return f"{turn.title} — {turn.section}" if turn.section else turn.title


def concat_query(turn: CanardTurn, max_history: int = DEFAULT_MAX_HISTORY) -> str:
    body = ConcatenationRewriter(max_history=max_history).rewrite(turn.history, turn.question)
    return f"{turn.title} {turn.section} {body}".strip()


def title_query(turn: CanardTurn) -> str:
    return f"{turn.title} {turn.question}"


def concat_questions_query(turn: CanardTurn, max_history: int = DEFAULT_MAX_HISTORY) -> str:
    """只拼历史里的问题。QuAC 的答案是从标准小节里原样摘的，拼进去等于把标准小节的原文塞进查询。"""
    body = ConcatenationRewriter(max_history=max_history, include_answers=False).rewrite(turn.history, turn.question)
    return f"{turn.title} {turn.section} {body}".strip()


def free_queries(turn: CanardTurn) -> dict[str, str]:
    """不需要调用 API 的几种查询。"""
    return {
        "raw": turn.question, "concat": concat_query(turn), "concat_q": concat_questions_query(turn),
        "title": title_query(turn), "topic": f"{turn.title} {turn.section} {turn.question}".strip(), "human": turn.rewrite,
    }


def is_substantial(turn: CanardTurn) -> bool:
    return token_f1(turn.question, [turn.rewrite]) < SUBSTANTIAL_F1


def sample_later_turns(turns: Sequence[CanardTurn], size: int, seed: int = 0) -> list[CanardTurn]:
    """固定种子从非首轮里抽 size 个，按原顺序返回。"""
    later = [i for i, turn in enumerate(turns) if turn.turn > 1]
    picked = sorted(random.Random(seed).sample(later, min(size, len(later))))
    return [turns[i] for i in picked]


def rerank_subset(sample: Sequence[CanardTurn], size: int, seed: int = 0) -> list[CanardTurn]:
    """从抽样里再固定种子抽 size 个做重排，保持原顺序。"""
    if size <= 0 or size >= len(sample):
        return list(sample)
    # 先固定抽 500 个的顺序，再取前 size 个：不同 size 得到的子集互相嵌套，缓存可以复用。
    order = random.Random(seed + 1).sample(range(len(sample)), min(len(sample), max(size, 500)))
    keep = set(order[:size])
    return [turn for i, turn in enumerate(sample) if i in keep]


# ---- 缓存 ----


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # 进程被中途停掉时，最后一行可能只写了一半；跳过，下次重算
    return rows


class JsonlCache:
    """按 key 追加写入的缓存。每算完一条就落盘，中断后重跑只补缺的。线程安全。"""

    def __init__(self, path: Path, key: str = "qid") -> None:
        self.path = path
        self.key = key
        self.rows = {row[key]: row for row in read_jsonl(path)}
        self._lock = threading.Lock()

    def __contains__(self, key: str) -> bool:
        return key in self.rows

    def get(self, key: str) -> dict | None:
        return self.rows.get(key)

    def put(self, row: dict) -> None:
        with self._lock:
            self.rows[row[self.key]] = row
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def haiku_rewrites(
    turns: Sequence[CanardTurn], rewriter, cache: JsonlCache, workers: int = 4
) -> dict[str, str]:
    """对缓存里没有的轮次调用改写器。失败的记下原因，评测时退回原话。"""
    todo = [turn for turn in turns if turn.qid not in cache]

    def one(turn: CanardTurn) -> None:
        try:
            text, error = rewriter.rewrite(turn.history, turn.question, topic=topic_of(turn)), None
        except RewriteError as exc:
            text, error = turn.question, exc.kind
        cache.put({"qid": turn.qid, "rewrite": text, "error": error, "model": getattr(rewriter, "model", rewriter.name)})

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            list(pool.map(one, todo))
    return {turn.qid: cache.get(turn.qid)["rewrite"] for turn in turns}


def record_usage(usage: Mapping[str, int], model: str, path: Path = USAGE_LOG) -> dict:
    """把这次运行的用量累加到磁盘上的总账里（缓存命中不花钱，所以总账只增加真正发出的调用）。"""
    total = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    for key in ("calls", "input_tokens", "output_tokens"):
        total[key] = total.get(key, 0) + usage.get(key, 0)
    total["model"] = model
    total["estimated_cost_usd"] = estimate_cost_usd(total, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(total, indent=2), encoding="utf-8")
    return total


# ---- 检索和指标 ----


def retrieve_cached(
    retriever: Retriever, turns: Sequence[CanardTurn], queries: Mapping[str, str], rerank: bool, cache: JsonlCache,
    top_k: int = 10,
) -> dict[str, list[int]]:
    """qid -> 前 top_k 个段落编号。缓存里有的不再检索。"""
    done = 0
    for turn in turns:
        if turn.qid in cache:
            continue
        hits = retriever.retrieve(queries[turn.qid], top_k=top_k, mode="hybrid", rerank=rerank)
        cache.put({"qid": turn.qid, "query": queries[turn.qid], "pids": unique_pids(hits)[:top_k]})
        done += 1
        if done % 200 == 0:
            print(f"  {cache.path.name}: {done} new", file=sys.stderr)
    return {turn.qid: cache.get(turn.qid)["pids"] for turn in turns}


def summarize(turns: Sequence[CanardTurn], pids: Mapping[str, Sequence[int]], gold: Mapping[str, int]) -> dict:
    n = len(turns)
    if n == 0:
        return {"questions": 0}
    row: dict = {"questions": n}
    for k in (1, 5):
        hits = sum(recall_at_k(pids[t.qid], gold[t.dialog_id], k) for t in turns)
        row[f"recall@{k}"] = hits / n
        row[f"recall@{k}_ci95"] = list(wilson_interval(hits, n))
    row["mrr@10"] = mean([reciprocal_rank(pids[t.qid], gold[t.dialog_id], 10) for t in turns])
    return row


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b, start=1):
            current.append(previous[j - 1] + 1 if x == y else max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, reference: str) -> float:
    """按词的 ROUGE-L F 值（最长公共子序列），归一化方式和 SQuAD 的 EM/F1 一样。"""
    p, r = normalize_answer(prediction).split(), normalize_answer(reference).split()
    if not p or not r:
        return float(p == r)
    lcs = lcs_length(p, r)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


def rewrite_quality(turns: Sequence[CanardTurn], queries: Mapping[str, Mapping[str, str]]) -> dict:
    """每种查询和人写改写的相似度。原话本身也算一行，作为“什么都不改”的基线。"""
    result = {}
    for name in queries:
        texts = queries[name]
        result[name] = {
            "token_f1": mean([token_f1(texts[t.qid], [t.rewrite]) for t in turns]),
            "rouge_l": mean([rouge_l(texts[t.qid], t.rewrite) for t in turns]),
            "exact": mean([float(normalize_answer(texts[t.qid]) == normalize_answer(t.rewrite)) for t in turns]),
        }
    return result


def rank_of(pids: Sequence[int], gold: int) -> int | None:
    return pids.index(gold) + 1 if gold in pids else None


def pick_examples(turns, queries, pids, gold, limit: int = 4) -> dict[str, list[dict]]:
    """好例子：原话没排第一、Haiku 改写排第一；坏例子：Haiku 改写前 5 都没有、人写的排第一。"""
    good, bad = [], []
    for turn in turns:
        g = gold[turn.dialog_id]
        ranks = {name: rank_of(pids[name][turn.qid], g) for name in pids}
        row = {
            "topic": topic_of(turn), "last_turn": list(turn.history[-1]) if turn.history else None,
            "question": turn.question, "haiku": queries["haiku"][turn.qid], "human": turn.rewrite, "ranks": ranks,
        }
        if ranks["haiku"] == 1 and ranks["raw"] != 1 and len(good) < limit:
            good.append(row)
        if (ranks["haiku"] is None or ranks["haiku"] > 5) and ranks["human"] == 1 and len(bad) < limit:
            bad.append(row)
    return {"good": good, "bad": bad}


# ---- 建索引 ----


def build_index(index_dir: Path | None = None) -> dict:
    from ragqa.chunking import paragraph_chunks
    from ragqa.embed import FastEmbedEmbedder
    from ragqa.store import save_index

    turns, pages = load_canard()
    passages, gold, stats = build_corpus(turns, pages)
    chunks = paragraph_chunks(passages)
    embedder = FastEmbedEmbedder()
    matrix = embedder.embed_passages([chunk.text for chunk in chunks])
    meta = {"embedder": embedder.name, "chunking": "paragraph", "source": "CANARD wiki test", **stats}
    save_index(index_dir or config.INDEX_DIR / INDEX_NAME, chunks, matrix, meta)
    (CACHE_DIR / "gold_by_dialog.json").write_text(json.dumps(gold), encoding="utf-8")
    return meta


# ---- 报告 ----


def _fmt(row: dict) -> str:
    if not row.get("questions"):
        return "— | — | — | —"
    c1 = row["recall@1_ci95"]
    return (f"{row['recall@1']:.3f} [{c1[0]:.3f}, {c1[1]:.3f}] | {row['recall@5']:.3f} | {row['mrr@10']:.3f} | "
            f"{row['questions']}")


def render_markdown(report: dict) -> str:
    cfg = report["config"]
    lines = [
        "# CANARD 多轮对话检索评测（真人数据）",
        "",
        f"命令：`{report['command']}`",
        "",
        f"数据：CANARD 测试集（带维基原文的版本）{cfg['turns']} 轮、{cfg['dialogs']} 段对话。"
        f"语料 {cfg['corpus']['gold_sections'] + cfg['corpus']['distractor_blocks']} 块：{cfg['corpus']['gold_sections']} 个标准小节 + "
        f"{cfg['corpus']['distractor_blocks']} 块同一批 {cfg['corpus']['pages']} 个维基页面里的其他内容（干扰项，约 {cfg['corpus']['target_words']} 词一块）。"
        "一轮的标准答案是它所在对话依据的那个小节。",
        f"Haiku 改写只在固定抽样上跑：非首轮 {cfg['sample_size']} 个（种子 {cfg['seed']}），模型 {cfg['rewrite_model']}，effort {cfg['rewrite_effort']}。",
        f"“改写改动大”：人写的改写和原话按词 F1 < {SUBSTANTIAL_F1}。",
        "",
        f"## 主表：抽样的 {cfg['sample_size']} 个非首轮，hybrid（不重排）",
        "",
        "| 查询 | Recall@1 [95% CI] | Recall@5 | MRR@10 | 题数 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in VARIANTS:
        lines.append(f"| {LABELS[name]} | {_fmt(report['sample_hybrid']['all'][name])} |")
    lines += ["", "同一批里“改写改动大”的子集：", "", "| 查询 | Recall@1 [95% CI] | Recall@5 | MRR@10 | 题数 |", "| --- | --- | --- | --- | --- |"]
    for name in VARIANTS:
        lines.append(f"| {LABELS[name]} | {_fmt(report['sample_hybrid']['substantial'][name])} |")
    lines += [
        "",
        "## 全部轮次，hybrid（不重排），不调用 API 的查询",
        "",
        "| 查询 | 子集 | Recall@1 [95% CI] | Recall@5 | MRR@10 | 题数 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for subset, label in (("all", "全部"), ("first", "首轮"), ("later", "非首轮"), ("substantial", "改写改动大")):
        for name in VARIANTS:
            row = report["full_hybrid"][subset].get(name)
            if row:
                lines.append(f"| {LABELS[name]} | {label} | {_fmt(row)} |")
    if report.get("sample_rerank"):
        lines += ["", f"## 加重排（hybrid + rerank），从抽样里再抽 {cfg['rerank_size']} 个", "",
                  "| 查询 | Recall@1 [95% CI] | Recall@5 | MRR@10 | 题数 |", "| --- | --- | --- | --- | --- |"]
        for name, row in report["sample_rerank"]["all"].items():
            lines.append(f"| {LABELS[name]} | {_fmt(row)} |")
    else:
        lines += ["", "## 没有做重排", "",
                  "交叉编码器重排在这台机器上每个查询要好几秒（运行时另一个任务占满了 CPU，实测每分钟只能重排 4 到 6 个查询），"
                  "1,000 个 × 5 种查询要十几个小时，所以这次只报不重排的 hybrid。重排会改变绝对数字，各查询之间的高低可能也会变。"]
    usage = report["rewrite"]["usage_total"]
    lines += [
        "",
        "## 改写和人写改写有多像（抽样那一批，不调用 API 的指标）",
        "",
        "| 查询 | 按词 F1 | ROUGE-L | 完全一致 |",
        "| --- | --- | --- | --- |",
    ]
    for name, row in report["rewrite"]["quality"].items():
        lines.append(f"| {LABELS[name]} | {row['token_f1']:.3f} | {row['rouge_l']:.3f} | {row['exact']:.3f} |")
    lines += [
        "",
        f"Haiku 改写失败退回原话：{report['rewrite']['failures']}。"
        f"所有 CANARD 运行累计调用 {usage['calls']} 次，输入 {usage['input_tokens']} token，输出 {usage['output_tokens']} token（含思考），"
        f"按公布价格估算约 ${usage['estimated_cost_usd']:.4f}（缓存命中的不计）。",
        "",
    ]
    for kind, title in (("good", "Haiku 改写救回来的例子（原话没排第 1，改写排第 1）"),
                        ("bad", "Haiku 改写没救回来的例子（改写前 5 都没有，人写的排第 1）")):
        lines += [f"## {title}", ""]
        for ex in report["examples"][kind] or []:
            last = f"Q: {ex['last_turn'][0]}  A: {ex['last_turn'][1][:150]}" if ex["last_turn"] else "（无）"
            lines += [
                f"- 话题：{ex['topic']}；上一轮：{last}",
                f"  - 原话：{ex['question']}",
                f"  - Haiku：{ex['haiku']}",
                f"  - 人写：{ex['human']}",
                "  - 标准小节名次（hybrid）：" + "，".join(f"{n} {r if r else '>10'}" for n, r in ex["ranks"].items()),
            ]
        if not report["examples"][kind]:
            lines.append("（没有）")
        lines.append("")
    return "\n".join(lines)


# ---- 主程序 ----


def subsets(turns: Sequence[CanardTurn]) -> dict[str, list[CanardTurn]]:
    return {
        "all": list(turns),
        "first": [t for t in turns if t.turn == 1],
        "later": [t for t in turns if t.turn > 1],
        "substantial": [t for t in turns if is_substantial(t)],
    }


def run_variants(
    retriever: Retriever, turns: Sequence[CanardTurn], queries: Mapping[str, Mapping[str, str]], rerank: bool,
    names: Sequence[str],
) -> dict[str, dict[str, list[int]]]:
    tag = "rerank" if rerank else "hybrid"
    out = {}
    for name in names:
        cache = JsonlCache(RUNS_DIR / f"{tag}_{name}.jsonl")
        out[name] = retrieve_cached(retriever, turns, queries[name], rerank, cache)
        print(f"{tag:6} {name:7} done ({len(turns)} turns)", file=sys.stderr)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Conversational retrieval on CANARD (human rewrites).")
    parser.add_argument("--build-index", action="store_true", help="build the CANARD corpus and index, then exit")
    parser.add_argument("--sample", type=int, default=1000, help="non-first turns for the Haiku rewrite")
    parser.add_argument("--rerank-sample", type=int, default=0,
                        help="also rerank this many of --sample (0 = no rerank; slow on CPU)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-new-calls", type=int, default=1000, help="refuse to make more API calls than this")
    parser.add_argument("--skip-full", action="store_true", help="skip the full-test-set hybrid runs")
    args = parser.parse_args()

    if args.build_index:
        print(json.dumps(build_index(), indent=2, ensure_ascii=False))
        return

    from ragqa.pipeline import load_pipeline

    turns, _ = load_canard(CANARD_PATH)
    gold = json.loads((CACHE_DIR / "gold_by_dialog.json").read_text(encoding="utf-8"))
    sample = sample_later_turns(turns, args.sample, seed=args.seed)

    rewriter = ClaudeConversationRewriter()
    cache = JsonlCache(REWRITE_CACHE)
    missing = sum(t.qid not in cache for t in sample)
    if missing > args.max_new_calls:
        raise SystemExit(f"{missing} rewrites missing from the cache, more than --max-new-calls={args.max_new_calls}")
    haiku = haiku_rewrites(sample, rewriter, cache, workers=args.workers)
    total_usage = record_usage(rewriter.usage, rewriter.model) if rewriter.usage["calls"] else (
        json.loads(USAGE_LOG.read_text(encoding="utf-8")) if USAGE_LOG.exists() else dict(rewriter.usage, estimated_cost_usd=0.0))
    print(f"haiku: {rewriter.usage['calls']} new calls this run; total {total_usage}", file=sys.stderr)

    free = {t.qid: free_queries(t) for t in turns}
    queries: dict[str, dict[str, str]] = {name: {q: v[name] for q, v in free.items()} for name in FREE}
    queries["haiku"] = haiku

    pipeline = load_pipeline(config.INDEX_DIR / INDEX_NAME, with_reranker=True)
    retriever = pipeline.retriever
    if retriever.reranker is None:
        raise SystemExit("reranker model not found locally")

    # 先跑快的（不重排），再跑慢的。重排在 CPU 上每个查询要一两秒，所以只在抽样里再抽一部分。
    sample_hybrid = run_variants(retriever, sample, queries, False, VARIANTS)
    full = {} if args.skip_full else run_variants(retriever, turns, queries, False, FREE)
    rerank_sample = rerank_subset(sample, args.rerank_sample, args.seed) if args.rerank_sample > 0 else []
    sample_rerank = run_variants(retriever, rerank_sample, queries, True, RERANK_VARIANTS) if rerank_sample else {}
    def split(members):
        return {"all": list(members), "substantial": [t for t in members if is_substantial(t)]}

    full_hybrid: dict = {}
    for subset, members in subsets(turns).items():
        full_hybrid[subset] = {name: summarize(members, full[name], gold) for name in full}
    report = {
        "command": "uv run --with pyarrow --env-file .env python -m ragqa.eval_canard " + " ".join(sys.argv[1:]),
        "config": {
            "turns": len(turns), "dialogs": len(gold), "sample_size": len(sample), "rerank_size": len(rerank_sample), "seed": args.seed,
            "rewrite_model": rewriter.model, "rewrite_effort": rewriter.effort,
            "corpus": json.loads((config.INDEX_DIR / INDEX_NAME / "meta.json").read_text(encoding="utf-8")),
            "substantial_f1": SUBSTANTIAL_F1, "concat_history_turns": DEFAULT_MAX_HISTORY,
        },
        "sample_hybrid": {s: {n: summarize(m, sample_hybrid[n], gold) for n in VARIANTS} for s, m in split(sample).items()},
        "sample_rerank": {s: {n: summarize(m, sample_rerank[n], gold) for n in RERANK_VARIANTS}
                          for s, m in split(rerank_sample).items()} if sample_rerank else None,
        "full_hybrid": full_hybrid,
        "rewrite": {
            "quality": rewrite_quality(sample, {n: queries[n] for n in ("raw", "title", "topic", "concat_q", "concat", "haiku")}),
            "failures": _count_errors(cache, sample),
            "usage_total": total_usage,
        },
        "examples": pick_examples(sample, queries, sample_hybrid, gold),
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "canard.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (config.RESULTS_DIR / "canard.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"wrote {config.RESULTS_DIR / 'canard.md'}")


def _count_errors(cache: JsonlCache, turns: Sequence[CanardTurn]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for turn in turns:
        error = cache.get(turn.qid).get("error")
        if error:
            counts[error] = counts.get(error, 0) + 1
    return counts


if __name__ == "__main__":
    main()
