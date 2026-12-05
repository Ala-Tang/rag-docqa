"""需要真实数据和模型文件的测试。文件不在本地时自动跳过，不会去下载。

准备好之后可以单独运行：
    uv run python -m ragqa.download
    uv run python -m ragqa.build_index
    uv run pytest -m integration
"""

from __future__ import annotations

import numpy as np
import pytest

from ragqa import config

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def squad():
    if not config.SQUAD_PATH.exists():
        pytest.skip("SQuAD file not downloaded")
    from ragqa.data import load_squad

    return load_squad(config.SQUAD_PATH)


@pytest.fixture(scope="module")
def real_embedder():
    from ragqa.embed import FastEmbedEmbedder

    try:
        return FastEmbedEmbedder()  # 只读本地缓存，缺文件会抛异常
    except Exception:  # noqa: BLE001
        pytest.skip("embedding model not downloaded")


@pytest.fixture(scope="module")
def real_reranker():
    from ragqa.rerank import load_reranker_if_available

    reranker = load_reranker_if_available()
    if reranker is None:
        pytest.skip("reranker model not downloaded")
    return reranker


def test_squad_dev_has_the_expected_shape(squad):
    passages, questions = squad
    assert len(passages) == 2067
    assert len(questions) == 10570
    assert all(0 <= q.gold_pid < len(passages) and q.answers for q in questions)
    assert len({p.text for p in passages}) == len(passages)  # 没有重复段落，标准答案不会有歧义


def test_gold_answers_appear_in_their_paragraph(squad):
    passages, questions = squad
    for question in questions[:500]:
        assert any(answer in passages[question.gold_pid].text for answer in question.answers)


def test_real_embeddings_are_384_dimensional_unit_vectors(real_embedder):
    matrix = real_embedder.embed_passages(["The Denver Broncos won Super Bowl 50.", "Oxygen is an element."])
    assert matrix.shape == (2, 384)
    assert matrix.dtype == np.float32
    assert np.linalg.norm(matrix, axis=1) == pytest.approx([1.0, 1.0], abs=1e-4)


def test_real_embeddings_capture_meaning_without_shared_words(real_embedder):
    from ragqa.dense import DenseIndex

    index = DenseIndex(
        real_embedder.embed_passages(
            ["The physician prescribed medicine for the illness.", "The stock market fell sharply on Monday."]
        )
    )
    # 查询和第一句没有共同的实词，BM25 找不到，向量能找到。
    assert index.search(real_embedder.embed_query("What did the doctor give the sick patient?"), 1)[0][0] == 0


def test_real_reranker_prefers_the_relevant_passage(real_reranker):
    scores = real_reranker.score(
        "Who won Super Bowl 50?",
        ["Paris is the capital of France.", "The Denver Broncos won Super Bowl 50."],
    )
    assert scores[1] > scores[0]


def test_real_index_answers_a_known_question(squad, real_embedder):
    from ragqa.store import IndexNotReady, build_retriever, load_index

    try:
        chunks, matrix, meta = load_index(config.INDEX_DIR / "paragraph")
    except IndexNotReady:
        pytest.skip("index not built")
    passages, questions = squad
    assert meta["embedder"] == real_embedder.name
    assert matrix.shape == (len(passages), 384)
    retriever = build_retriever(chunks, matrix, real_embedder)
    question = questions[0]  # "Which NFL team represented the AFC at Super Bowl 50?"
    for mode in ("bm25", "dense", "hybrid"):
        pids = [hit.chunk.pid for hit in retriever.retrieve(question.text, top_k=5, mode=mode)]
        assert question.gold_pid in pids
