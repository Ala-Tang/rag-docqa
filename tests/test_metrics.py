from __future__ import annotations

import pytest

from ragqa.metrics import (
    exact_match,
    mean,
    normalize_answer,
    percentile,
    recall_at_k,
    reciprocal_rank,
    token_f1,
    wilson_interval,
)


def test_recall_at_k_depends_on_the_cutoff():
    ranked = [7, 3, 9, 1]
    assert recall_at_k(ranked, gold_id=9, k=1) == 0.0
    assert recall_at_k(ranked, gold_id=9, k=2) == 0.0
    assert recall_at_k(ranked, gold_id=9, k=3) == 1.0
    assert recall_at_k(ranked, gold_id=9, k=10) == 1.0
    assert recall_at_k(ranked, gold_id=42, k=10) == 0.0


def test_reciprocal_rank():
    ranked = [7, 3, 9, 1]
    assert reciprocal_rank(ranked, gold_id=7, k=10) == 1.0
    assert reciprocal_rank(ranked, gold_id=1, k=10) == 0.25
    assert reciprocal_rank(ranked, gold_id=1, k=3) == 0.0  # 排第 4，截断在 3
    assert reciprocal_rank(ranked, gold_id=42, k=10) == 0.0
    assert reciprocal_rank([], gold_id=1, k=10) == 0.0


def test_mrr_and_recall_on_a_toy_run():
    # 三个问题：标准段落分别排第 1、第 2、没找到。
    rankings = [[5, 6], [6, 5], [8, 9]]
    gold = [5, 5, 5]
    mrr = mean([reciprocal_rank(r, g, 10) for r, g in zip(rankings, gold)])
    assert mrr == pytest.approx((1 + 0.5 + 0) / 3)
    assert mean([recall_at_k(r, g, 1) for r, g in zip(rankings, gold)]) == pytest.approx(1 / 3)
    assert mean([recall_at_k(r, g, 2) for r, g in zip(rankings, gold)]) == pytest.approx(2 / 3)


def test_mean_of_nothing_is_zero():
    assert mean([]) == 0.0


def test_percentile_nearest_rank():
    values = [10, 1, 9, 2, 8, 3, 7, 4, 6, 5]
    assert percentile(values, 50) == 5
    assert percentile(values, 95) == 10
    assert percentile(values, 100) == 10
    assert percentile(values, 1) == 1
    assert percentile([42.0], 95) == 42.0
    assert percentile([], 95) == 0.0


def test_wilson_interval_matches_hand_computation():
    # 50 / 100：中心 0.5，半宽 1.96 * sqrt(0.0025 + 0.00009604) / 1.038416 = 0.0962
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-4)
    assert high == pytest.approx(0.5962, abs=1e-4)


def test_wilson_interval_at_the_edges():
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.2775, abs=1e-4)  # 0 / 10 也不能说真实比例就是 0
    low, high = wilson_interval(10, 10)
    assert high == 1.0
    assert low == pytest.approx(0.7225, abs=1e-4)
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_wilson_interval_narrows_with_more_data():
    small = wilson_interval(8, 10)
    large = wilson_interval(800, 1000)
    assert (large[1] - large[0]) < (small[1] - small[0])


def test_normalize_answer():
    assert normalize_answer("The  Denver Broncos!") == "denver broncos"
    assert normalize_answer("an apple, a day") == "apple day"
    assert normalize_answer("U.S.A.") == "usa"
    # 只去掉独立的冠词，不动单词里面的字母。
    assert normalize_answer("Theatre") == "theatre"


def test_exact_match_uses_normalised_text_and_any_gold():
    assert exact_match("the Denver Broncos", ["Denver Broncos"]) == 1.0
    assert exact_match("Broncos", ["Denver Broncos"]) == 0.0
    assert exact_match("1963", ["in 1963", "1963"]) == 1.0
    assert exact_match("", ["1963"]) == 0.0


def test_token_f1_matches_hand_computation():
    # 预测 3 个词，标准答案 2 个词，重合 2 个：P = 2/3，R = 1，F1 = 0.8
    assert token_f1("Denver Broncos team", ["Denver Broncos"]) == pytest.approx(0.8)
    # 预测 1 个词，标准答案 2 个词，重合 1 个：P = 1，R = 1/2，F1 = 2/3
    assert token_f1("Broncos", ["Denver Broncos"]) == pytest.approx(2 / 3)
    assert token_f1("Carolina Panthers", ["Denver Broncos"]) == 0.0


def test_token_f1_counts_repeated_words_once_per_occurrence():
    # 预测 "big big dog"，标准答案 "big dog"：重合按次数取小，是 2 不是 3。
    assert token_f1("big big dog", ["big dog"]) == pytest.approx(0.8)


def test_token_f1_takes_the_best_gold_answer():
    assert token_f1("February 7, 2016", ["2016", "February 7, 2016"]) == 1.0


def test_token_f1_with_empty_strings():
    assert token_f1("", ["Denver"]) == 0.0
    assert token_f1("the", ["a"]) == 1.0  # 归一化后两边都为空
    assert token_f1("Denver", []) == 0.0
