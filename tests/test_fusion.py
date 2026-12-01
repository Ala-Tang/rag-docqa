from __future__ import annotations

import pytest

from ragqa.fusion import reciprocal_rank_fusion


def test_scores_match_hand_computation():
    # 两路：A = [1, 2, 3]，B = [2, 3, 4]，k = 60。
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [2, 3, 4]], k=60))
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)  # A 第 2，B 第 1
    assert fused[3] == pytest.approx(1 / 63 + 1 / 62)  # A 第 3，B 第 2
    assert fused[1] == pytest.approx(1 / 61)  # 只在 A 里，第 1
    assert fused[4] == pytest.approx(1 / 63)  # 只在 B 里，第 3
    assert fused[2] == pytest.approx(0.032522, abs=1e-6)


def test_order_follows_fused_score():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 3, 4]], k=60)
    assert [doc for doc, _ in fused] == [2, 3, 1, 4]


def test_document_found_by_both_beats_a_single_first_place():
    # 2 在两路里都排第 2；1 和 3 各在一路里排第 1。
    fused = reciprocal_rank_fusion([[1, 2], [3, 2]], k=60)
    assert fused[0][0] == 2


def test_k_controls_how_much_top_ranks_dominate():
    # X(=7) 只在 A 里排第 1；Y(=8) 在 A 里第 2、在 B 里第 3。
    rankings = [[7, 8, 1], [2, 3, 8]]
    # k = 0：X 得 1，Y 得 1/2 + 1/3 = 0.833，头名更重要。
    small = dict(reciprocal_rank_fusion(rankings, k=0))
    assert small[7] == pytest.approx(1.0)
    assert small[8] == pytest.approx(1 / 2 + 1 / 3)
    assert small[7] > small[8]
    # k = 60：X 得 1/61，Y 得 1/62 + 1/63，被两路同时召回更重要。
    large = dict(reciprocal_rank_fusion(rankings, k=60))
    assert large[8] > large[7]


def test_single_ranking_keeps_its_order():
    assert [doc for doc, _ in reciprocal_rank_fusion([[5, 3, 9]])] == [5, 3, 9]


def test_ties_are_broken_by_document_id():
    fused = reciprocal_rank_fusion([[9], [4]], k=60)
    assert [doc for doc, _ in fused] == [4, 9]
    assert fused[0][1] == fused[1][1]


def test_top_k_truncates():
    assert len(reciprocal_rank_fusion([[1, 2, 3], [4, 5, 6]], top_k=2)) == 2


def test_empty_input():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_one_empty_ranking_does_not_change_the_other():
    assert [doc for doc, _ in reciprocal_rank_fusion([[1, 2], []])] == [1, 2]


def test_negative_k_is_rejected():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1]], k=-1)


def test_three_way_fusion():
    fused = dict(reciprocal_rank_fusion([[1, 2], [2, 1], [2, 3]], k=1))
    assert fused[2] == pytest.approx(1 / 3 + 1 / 2 + 1 / 2)
    assert fused[1] == pytest.approx(1 / 2 + 1 / 3)
    assert fused[3] == pytest.approx(1 / 3)
