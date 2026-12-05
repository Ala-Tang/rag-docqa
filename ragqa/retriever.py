"""检索的总入口：BM25、向量、混合三种模式，后面可以再接一步重排。

    问题 ──> BM25 ───┐
        └─> 向量 ───┴─> RRF 融合 ──> （可选）重排 ──> 前 top_k 个
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from ragqa import config
from ragqa.bm25 import BM25Index
from ragqa.chunking import Chunk
from ragqa.dense import DenseIndex
from ragqa.embed import Embedder
from ragqa.fusion import reciprocal_rank_fusion
from ragqa.rerank import Reranker

Mode = Literal["bm25", "dense", "hybrid"]
MODES: tuple[str, ...] = ("bm25", "dense", "hybrid")


class RerankerUnavailable(RuntimeError):
    """请求了重排，但没有加载重排模型。"""


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # 最终排序用的分数；不同模式下量纲不同，不能跨模式比较
    # 各阶段的原始分数（bm25 / dense / rrf / rerank），用来解释为什么排在这里。
    scores: dict[str, float] = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        bm25: BM25Index,
        dense: DenseIndex,
        embedder: Embedder,
        reranker: Reranker | None = None,
        rrf_k: int = config.RRF_K,
        fusion_depth: int = config.FUSION_DEPTH,
        rerank_depth: int = config.RERANK_DEPTH,
    ) -> None:
        if not (len(chunks) == len(bm25) == len(dense)):
            raise ValueError("chunks, BM25 index and dense index must have the same size")
        self.chunks = list(chunks)
        self.bm25 = bm25
        self.dense = dense
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.fusion_depth = fusion_depth
        self.rerank_depth = rerank_depth

    def retrieve(self, query: str, top_k: int = 10, mode: Mode = "hybrid", rerank: bool = False) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode!r}")
        if rerank and self.reranker is None:
            raise RerankerUnavailable("reranker model is not loaded")
        # 要重排时，第一阶段多取一些候选，给重排模型纠正排序的余地。
        depth = max(top_k, self.rerank_depth) if rerank else top_k
        hits = self._first_stage(query, mode, depth)
        if rerank:
            hits = self._rerank(query, hits)
        return hits[:top_k]

    def _first_stage(self, query: str, mode: Mode, depth: int) -> list[Hit]:
        if mode == "bm25":
            return [
                Hit(self.chunks[i], score, {"bm25": score}) for i, score in self.bm25.search(query, depth)
            ]
        if mode == "dense":
            vector = self.embedder.embed_query(query)
            return [
                Hit(self.chunks[i], score, {"dense": score}) for i, score in self.dense.search(vector, depth)
            ]
        # 混合：两路各取 fusion_depth 个候选。只在一路里出现的文档也会进入融合结果。
        pool = max(depth, self.fusion_depth)
        sparse = dict(self.bm25.search(query, pool))
        dense = dict(self.dense.search(self.embedder.embed_query(query), pool))
        fused = reciprocal_rank_fusion([list(sparse), list(dense)], k=self.rrf_k, top_k=depth)
        hits: list[Hit] = []
        for i, score in fused:
            scores = {"rrf": score}
            if i in sparse:
                scores["bm25"] = sparse[i]
            if i in dense:
                scores["dense"] = dense[i]
            hits.append(Hit(self.chunks[i], score, scores))
        return hits

    def _rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        assert self.reranker is not None
        new_scores = self.reranker.score(query, [hit.chunk.text for hit in hits])
        rescored = [
            Hit(hit.chunk, score, {**hit.scores, "rerank": score}) for hit, score in zip(hits, new_scores)
        ]
        # sorted 是稳定排序：重排分数相同时保留第一阶段的先后顺序。
        return sorted(rescored, key=lambda hit: -hit.score)


def unique_pids(hits: Sequence[Hit]) -> list[int]:
    """把块的排名折算成段落的排名：同一个段落只保留它最靠前的那一块。"""
    return list(dict.fromkeys(hit.chunk.pid for hit in hits))
