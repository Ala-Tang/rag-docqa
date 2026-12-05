"""倒数排名融合（Reciprocal Rank Fusion，Cormack 等 2009）。

BM25 的分数没有上限，余弦相似度在 -1 到 1 之间，两种分数不能直接相加。
RRF 不看分数，只看名次：

    rrf(d) = 对每一路检索求和  1 / (k + d 在这一路里的名次)

名次从 1 开始；某一路没有返回 d，这一路就不贡献分数。
k 越小，越看重各路的头部名次；k 越大，名次之间的差距被抹平，更接近“被几路同时召回”。
"""

from __future__ import annotations

from collections.abc import Sequence

from ragqa import config


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], k: int = config.RRF_K, top_k: int | None = None
) -> list[tuple[int, float]]:
    """rankings 里每个元素是一路检索按相关性从高到低排好的文档编号。"""
    if k < 0:
        raise ValueError("k must not be negative")
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    # 分数相同时按编号排，保证结果可复现。
    ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return ordered if top_k is None else ordered[:top_k]
