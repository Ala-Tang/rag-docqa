"""MultiHop-RAG 数据集（Tang 和 Yang，2024）：读文章和问题，切块，建索引。

    uv run python -m ragqa.multihop_data            # 打印统计
    uv run python -m ragqa.multihop_data --build    # 建索引到 data/index/multihop/

语料是 609 篇 2023 年 9 到 12 月的英文新闻，平均约 1,750 词一篇，比 SQuAD 的段落长得多，必须切块。
2,556 个问题分四类：comparison（比较两篇报道）、inference（从几篇报道推出一个实体）、
temporal（按时间先后比较）、null（语料里没有答案，标准答案是 "Insufficient information."）。
每个问题的 evidence_list 列出支撑它的文章和原句（fact），原句在文章正文里能逐字找到，
所以“哪几个块是标准证据”可以精确算出来，不用人工标注。

切块：按句子切，每 8 句一个窗口，相邻窗口共用 2 句（约 180 词，在 bge-small 和重排模型
512 token 的上限之内）。每个块前面加一行“来源 | 日期 | 标题”：这个数据集的问题经常写
“according to TechCrunch”“published on October 7”，这些信息只在文章元数据里，不在正文里。
块的 start / end 仍然指正文里的字符位置，标准证据块按“和原句的字符区间有重叠”来判断。
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ragqa import config
from ragqa.chunking import Chunk, split_sentences, window_ranges
from ragqa.data import Passage

MULTIHOP_DIR = config.DATA_DIR / "multihoprag"
CORPUS_PATH = MULTIHOP_DIR / "corpus.json"
QUERIES_PATH = MULTIHOP_DIR / "MultiHopRAG.json"
INDEX_NAME = "multihop"
WINDOW = 8
OVERLAP = 2
QUESTION_TYPES = ("comparison_query", "inference_query", "temporal_query", "null_query")
NULL_ANSWER = "Insufficient information."


@dataclass(frozen=True)
class Article:
    pid: int
    title: str
    source: str
    published_at: str  # ISO 时间，比如 2023-10-07T14:00:29+00:00
    url: str
    body: str

    def header(self) -> str:
        return f"{self.source} | {self.published_at[:10]} | {self.title}"


@dataclass(frozen=True)
class Evidence:
    pid: int
    fact: str
    start: int  # 原句在正文里的字符区间
    end: int


@dataclass(frozen=True)
class MultiHopQuery:
    qid: str
    text: str
    answer: str
    qtype: str
    evidence: tuple[Evidence, ...]

    @property
    def evidence_pids(self) -> tuple[int, ...]:
        """支撑这个问题的文章（去重，保持原顺序）。null 问题为空。"""
        return tuple(dict.fromkeys(e.pid for e in self.evidence))


def load_articles(path: Path = CORPUS_PATH) -> list[Article]:
    with Path(path).open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    return [
        Article(pid=i, title=row["title"], source=row["source"], published_at=row["published_at"], url=row["url"], body=row["body"])
        for i, row in enumerate(rows)
    ]


def load_queries(articles: Sequence[Article], path: Path = QUERIES_PATH) -> list[MultiHopQuery]:
    """按 url 把证据对到文章上。证据原句找不到时 start = end = -1（这个数据集里没有出现）。"""
    by_url = {article.url: article for article in articles}
    with Path(path).open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    queries: list[MultiHopQuery] = []
    for i, row in enumerate(rows):
        evidence = []
        for item in row["evidence_list"]:
            article = by_url[item["url"]]
            start = article.body.find(item["fact"])
            end = start + len(item["fact"]) if start >= 0 else -1
            evidence.append(Evidence(pid=article.pid, fact=item["fact"], start=start, end=end))
        queries.append(
            MultiHopQuery(qid=f"mh{i}", text=row["query"].strip(), answer=row["answer"], qtype=row["question_type"], evidence=tuple(evidence))
        )
    return queries


def article_chunks(articles: Sequence[Article], window: int = WINDOW, overlap: int = OVERLAP) -> list[Chunk]:
    """句子窗口切块，每块前面加一行元数据。"""
    chunks: list[Chunk] = []
    for article in articles:
        sentences = split_sentences(article.body)
        for first, last in window_ranges(len(sentences), window, overlap):
            start, end = sentences[first][0], sentences[last - 1][1]
            chunks.append(
                Chunk(
                    chunk_id=len(chunks),
                    pid=article.pid,
                    title=article.title,
                    text=f"{article.header()}\n{article.body[start:end]}",
                    start=start,
                    end=end,
                )
            )
    return chunks


def gold_chunk_ids(query: MultiHopQuery, chunks_by_pid: dict[int, list[Chunk]]) -> set[int]:
    """和任一证据原句在正文里的字符区间有重叠的块。"""
    gold: set[int] = set()
    for item in query.evidence:
        for chunk in chunks_by_pid.get(item.pid, []):
            if item.start < chunk.end and chunk.start < item.end:
                gold.add(chunk.chunk_id)
    return gold


def stratified_sample(queries: Sequence[MultiHopQuery], per_type: int, seed: int = 0, offset: int = 0) -> list[MultiHopQuery]:
    """每种题型各取 per_type 个：固定种子打乱后取 [offset, offset + per_type)。不同 offset 互不重叠。"""
    picked: list[MultiHopQuery] = []
    for qtype in QUESTION_TYPES:
        pool = [q for q in queries if q.qtype == qtype]
        order = list(range(len(pool)))
        random.Random(f"{seed}-{qtype}").shuffle(order)
        picked += [pool[i] for i in order[offset : offset + per_type]]
    return picked


def as_passages(articles: Sequence[Article]) -> list[Passage]:
    return [Passage(pid=a.pid, title=a.title, text=a.body) for a in articles]


def build_index(index_dir: Path | None = None) -> dict:
    from ragqa.embed import FastEmbedEmbedder
    from ragqa.store import save_index

    articles = load_articles()
    chunks = article_chunks(articles)
    embedder = FastEmbedEmbedder()
    started = time.perf_counter()
    matrix = embedder.embed_passages([chunk.text for chunk in chunks])
    seconds = time.perf_counter() - started
    meta = {
        "embedder": embedder.name,
        "chunking": "sentence_window+header",
        "window": WINDOW,
        "overlap": OVERLAP,
        "passages": len(articles),
        "dataset": "MultiHop-RAG",
    }
    save_index(index_dir or config.INDEX_DIR / INDEX_NAME, chunks, matrix, meta)
    return {**meta, "chunks": len(chunks), "embed_seconds": round(seconds, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="MultiHop-RAG statistics and index building.")
    parser.add_argument("--build", action="store_true", help=f"build data/index/{INDEX_NAME}/")
    args = parser.parse_args()
    articles = load_articles()
    queries = load_queries(articles)
    chunks = article_chunks(articles)
    words = sorted(len(c.text.split()) for c in chunks)
    print(f"articles {len(articles)}  queries {len(queries)}  {dict(Counter(q.qtype for q in queries))}")
    print(f"chunks {len(chunks)}  words per chunk median {words[len(words) // 2]}  max {words[-1]}")
    by_pid: dict[int, list[Chunk]] = {}
    for chunk in chunks:
        by_pid.setdefault(chunk.pid, []).append(chunk)
    answerable = [q for q in queries if q.qtype != "null_query"]
    print(f"gold chunks per answerable query: mean {sum(len(gold_chunk_ids(q, by_pid)) for q in answerable) / len(answerable):.2f}")
    if args.build:
        print(build_index())


if __name__ == "__main__":
    main()
