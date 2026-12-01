"""把检索和生成串起来：问题 -> 检索 -> 给段落编号 -> 生成答案，并分段计时。"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ragqa import config
from ragqa.generate import Answer, ContextPassage, ExtractiveGenerator, Generator
from ragqa.retriever import Hit, Mode, Retriever


@dataclass(frozen=True)
class PipelineResult:
    question: str
    answer: Answer
    hits: list[Hit]
    timing_ms: dict[str, float]  # retrieve / generate / total


def to_context(hits: Sequence[Hit]) -> list[ContextPassage]:
    """按检索名次从 1 开始编号。答案里的引用编号指的就是这个编号。"""
    return [
        ContextPassage(number=number, title=hit.chunk.title, text=hit.chunk.text)
        for number, hit in enumerate(hits, start=1)
    ]


class RagPipeline:
    def __init__(self, retriever: Retriever, generator: Generator) -> None:
        self.retriever = retriever
        self.generator = generator

    def ask(self, question: str, top_k: int = 5, mode: Mode = "hybrid", rerank: bool = False) -> PipelineResult:
        started = time.perf_counter()
        hits = self.retriever.retrieve(question, top_k=top_k, mode=mode, rerank=rerank)
        retrieved = time.perf_counter()
        answer = self.generator.generate(question, to_context(hits))
        finished = time.perf_counter()
        timing = {
            "retrieve": (retrieved - started) * 1000.0,
            "generate": (finished - retrieved) * 1000.0,
            "total": (finished - started) * 1000.0,
        }
        return PipelineResult(question=question, answer=answer, hits=hits, timing_ms=timing)


def make_generator(name: str) -> Generator:
    if name == "extractive":
        return ExtractiveGenerator()
    if name == "claude":
        # 用到时才导入：默认的离线模式不需要构造 Anthropic 客户端。
        from ragqa.llm import ClaudeGenerator

        return ClaudeGenerator()
    raise ValueError(f"unknown generator: {name!r} (expected 'extractive' or 'claude')")


def load_pipeline(
    index_dir: Path | None = None, generator: str = "extractive", with_reranker: bool = True
) -> RagPipeline:
    """从磁盘上的索引和本地模型缓存搭出整条链路。这一步不访问网络。"""
    from ragqa.embed import FastEmbedEmbedder
    from ragqa.rerank import load_reranker_if_available
    from ragqa.store import IndexNotReady, build_retriever, load_index

    chunks, matrix, meta = load_index(index_dir or config.INDEX_DIR / "paragraph")
    embedder = FastEmbedEmbedder()
    # 查询向量和段落向量必须出自同一个模型，否则两者不在同一个空间里，相似度没有意义。
    if meta.get("embedder") != embedder.name:
        raise IndexNotReady(f"index was built with {meta.get('embedder')!r}, not {embedder.name!r}")
    reranker = load_reranker_if_available() if with_reranker else None
    retriever = build_retriever(chunks, matrix, embedder, reranker)
    return RagPipeline(retriever, make_generator(generator))
