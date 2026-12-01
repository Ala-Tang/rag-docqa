from __future__ import annotations

import pytest

from ragqa.chunking import sentence_window_chunks
from ragqa.data import Passage
from ragqa.fusion import reciprocal_rank_fusion
from ragqa.retriever import Hit, Retriever, RerankerUnavailable, unique_pids
from ragqa.store import build_retriever
from tests.conftest import FakeEmbedder, FakeReranker, make_retriever

OXYGEN, TESLA, WARSAW = 2, 3, 1


def test_bm25_mode_finds_the_passage_by_keywords(retriever: Retriever):
    hits = retriever.retrieve("Who discovered oxygen?", top_k=3, mode="bm25")
    assert hits[0].chunk.pid == OXYGEN
    assert set(hits[0].scores) == {"bm25"}
    assert hits[0].score == hits[0].scores["bm25"]


def test_dense_mode_embeds_the_query_and_searches(retriever: Retriever, embedder: FakeEmbedder):
    hits = retriever.retrieve("Tesla induction motor", top_k=2, mode="dense")
    assert hits[0].chunk.pid == TESLA
    assert set(hits[0].scores) == {"dense"}
    assert embedder.queries == ["Tesla induction motor"]


def test_bm25_mode_does_not_call_the_embedder(retriever: Retriever, embedder: FakeEmbedder):
    retriever.retrieve("capital of Poland", mode="bm25")
    assert embedder.queries == []


def test_hybrid_mode_reports_component_scores(retriever: Retriever):
    hits = retriever.retrieve("What is the capital of Poland?", top_k=3, mode="hybrid")
    assert hits[0].chunk.pid == WARSAW
    assert {"rrf", "bm25", "dense"} <= set(hits[0].scores)
    assert hits[0].score == hits[0].scores["rrf"]


def test_hybrid_ranking_is_the_rrf_of_both_rankings(retriever: Retriever):
    query = "Amazon basin in Brazil"
    sparse = [i for i, _ in retriever.bm25.search(query, retriever.fusion_depth)]
    dense = [i for i, _ in retriever.dense.search(retriever.embedder.embed_query(query), retriever.fusion_depth)]
    expected = reciprocal_rank_fusion([sparse, dense], k=retriever.rrf_k, top_k=6)
    hits = retriever.retrieve(query, top_k=6, mode="hybrid")
    assert [hit.chunk.chunk_id for hit in hits] == [i for i, _ in expected]
    assert [hit.score for hit in hits] == pytest.approx([score for _, score in expected])


def test_hybrid_includes_documents_found_by_only_one_ranker(retriever: Retriever):
    # BM25 只返回包含查询词的文档；向量检索总会给每个文档一个分数。
    hits = retriever.retrieve("TARDIS", top_k=6, mode="hybrid")
    assert len(hits) == 6
    assert "bm25" in hits[0].scores
    assert any("bm25" not in hit.scores for hit in hits)


def test_top_k_limits_results(retriever: Retriever):
    assert len(retriever.retrieve("oxygen", top_k=2, mode="dense")) == 2
    assert len(retriever.retrieve("oxygen", top_k=1, mode="hybrid")) == 1


def test_rerank_changes_the_order(passages: list[Passage], embedder: FakeEmbedder):
    reranker = FakeReranker(favourite="TARDIS")
    retriever = make_retriever(passages, embedder, reranker)
    query = "Who discovered oxygen?"
    assert retriever.retrieve(query, top_k=1, mode="hybrid")[0].chunk.title == "Oxygen"
    reranked = retriever.retrieve(query, top_k=3, mode="hybrid", rerank=True)
    assert reranked[0].chunk.title == "Doctor Who"
    assert reranked[0].scores["rerank"] == 1.0
    assert "rrf" in reranked[0].scores  # 第一阶段的分数保留下来，便于对比
    assert reranker.calls[0][0] == query


def test_rerank_sees_more_candidates_than_top_k(passages: list[Passage], embedder: FakeEmbedder):
    reranker = FakeReranker(favourite="nothing matches this")
    retriever = make_retriever(passages, embedder, reranker)
    retriever.rerank_depth = 4
    hits = retriever.retrieve("oxygen", top_k=1, mode="dense", rerank=True)
    assert len(hits) == 1
    assert len(reranker.calls[0][1]) == 4


def test_rerank_keeps_first_stage_order_on_ties(passages: list[Passage], embedder: FakeEmbedder):
    retriever = make_retriever(passages, embedder, FakeReranker(favourite="nothing matches this"))
    before = [h.chunk.pid for h in retriever.retrieve("oxygen element", top_k=4, mode="hybrid")]
    after = [h.chunk.pid for h in retriever.retrieve("oxygen element", top_k=4, mode="hybrid", rerank=True)]
    assert after == before


def test_rerank_without_a_reranker_is_an_error(retriever: Retriever):
    with pytest.raises(RerankerUnavailable):
        retriever.retrieve("oxygen", rerank=True)


def test_unknown_mode_is_rejected(retriever: Retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("oxygen", mode="splade")  # type: ignore[arg-type]


def test_index_sizes_must_agree(passages: list[Passage], embedder: FakeEmbedder, retriever: Retriever):
    with pytest.raises(ValueError):
        Retriever(retriever.chunks[:-1], retriever.bm25, retriever.dense, embedder)


def test_query_without_indexable_words(retriever: Retriever):
    assert retriever.retrieve("???", mode="bm25") == []
    # 向量检索没有“不匹配”的概念，仍然返回最近的几个。
    assert len(retriever.retrieve("???", top_k=2, mode="dense")) == 2


def test_unique_pids_collapses_chunks_to_passages(passages: list[Passage], embedder: FakeEmbedder):
    chunks = sentence_window_chunks(passages, window=2, overlap=1)
    matrix = embedder.embed_passages([chunk.text for chunk in chunks])
    retriever = build_retriever(chunks, matrix, embedder)
    hits = retriever.retrieve("oxygen", top_k=4, mode="bm25")
    # 氧气这一段的两个块都含有 oxygen，都会被召回。
    assert [hit.chunk.pid for hit in hits] == [OXYGEN, OXYGEN]
    assert unique_pids(hits) == [OXYGEN]


def test_unique_pids_keeps_first_occurrence_order(retriever: Retriever):
    a, b = retriever.chunks[0], retriever.chunks[1]
    hits = [Hit(b, 3.0), Hit(a, 2.0), Hit(b, 1.0)]
    assert unique_pids(hits) == [1, 0]
