from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from ragqa.dense import DenseIndex, l2_normalize
from tests.conftest import FakeEmbedder


def test_l2_normalize_gives_unit_rows():
    normalised = l2_normalize(np.array([[3.0, 4.0], [0.0, 2.0]]))
    assert np.allclose(normalised, [[0.6, 0.8], [0.0, 1.0]])
    assert normalised.dtype == np.float32


def test_l2_normalize_leaves_zero_rows_alone():
    normalised = l2_normalize(np.array([[0.0, 0.0], [1.0, 0.0]]))
    assert not np.isnan(normalised).any()
    assert normalised[0].tolist() == [0.0, 0.0]


def test_scores_are_cosine_similarities():
    index = DenseIndex(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    results = dict(index.search(np.array([1.0, 1.0]), top_k=3))
    assert results[2] == pytest.approx(1.0)
    assert results[0] == pytest.approx(1 / math.sqrt(2))  # 夹角 45 度
    assert results[1] == pytest.approx(1 / math.sqrt(2))


def test_results_are_sorted_by_similarity():
    index = DenseIndex(np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]))
    assert [i for i, _ in index.search(np.array([1.0, 0.1]), top_k=3)] == [1, 2, 0]


def test_vector_length_does_not_change_the_ranking():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    scaled = matrix * np.array([[10.0], [0.1], [3.0]])
    query = np.array([0.2, 0.9])
    plain = DenseIndex(matrix).search(query, 3)
    rescaled = DenseIndex(scaled).search(query * 7, 3)
    assert [i for i, _ in plain] == [i for i, _ in rescaled] == [1, 2, 0]
    assert [score for _, score in plain] == pytest.approx([score for _, score in rescaled])


def test_top_k_is_clamped_to_index_size():
    index = DenseIndex(np.eye(3))
    assert len(index.search(np.array([1.0, 0.0, 0.0]), top_k=10)) == 3
    assert len(index.search(np.array([1.0, 0.0, 0.0]), top_k=2)) == 2
    assert index.search(np.array([1.0, 0.0, 0.0]), top_k=0) == []


def test_ties_are_broken_by_row_number():
    index = DenseIndex(np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]))
    assert [i for i, _ in index.search(np.array([1.0, 0.0]), top_k=3)] == [0, 1, 2]


def test_dimension_mismatch_is_rejected():
    index = DenseIndex(np.eye(3))
    with pytest.raises(ValueError):
        index.search(np.array([1.0, 0.0]))


def test_matrix_must_be_two_dimensional():
    with pytest.raises(ValueError):
        DenseIndex(np.array([1.0, 2.0, 3.0]))


def test_save_and_load_round_trip(tmp_path: Path):
    index = DenseIndex(np.array([[3.0, 4.0], [1.0, 0.0]]))
    path = tmp_path / "embeddings.npy"
    index.save(path)
    loaded = DenseIndex.load(path)
    assert len(loaded) == 2
    assert loaded.dim == 2
    assert np.array_equal(loaded.matrix, index.matrix)
    # 第 1 行和查询同向（相似度 1），第 0 行是 (0.6, 0.8)，相似度 0.6。
    results = loaded.search(np.array([1.0, 0.0]))
    assert [i for i, _ in results] == [1, 0]
    assert [score for _, score in results] == pytest.approx([1.0, 0.6])


def test_fake_embedder_puts_related_text_closer():
    embedder = FakeEmbedder()
    matrix = embedder.embed_passages(["oxygen is a chemical element", "tesla built an induction motor"])
    index = DenseIndex(matrix)
    assert index.search(embedder.embed_query("which element is oxygen"), top_k=1)[0][0] == 0
    assert index.search(embedder.embed_query("who built the motor"), top_k=1)[0][0] == 1
