"""BM25 的打分和手算结果逐项对照。

小语料（不去停用词、不做词干化，方便手算）：
    d0 = "cat sat mat"          长度 3
    d1 = "cat cat dog"          长度 3
    d2 = "dog bird fish bird"   长度 4
N = 3，平均长度 avgdl = 10 / 3。手算用 k1 = 1.5，b = 0.75；
测试里显式传入这两个值，所以和项目的默认参数无关。
"""

from __future__ import annotations

import math

import pytest

from ragqa.bm25 import BM25Index
from ragqa.tokenizer import Tokenizer

DOCS = ["cat sat mat", "cat cat dog", "dog bird fish bird"]
RAW = Tokenizer(remove_stopwords=False, stem=False)
K1, B = 1.5, 0.75

# idf(cat)：df = 2，ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1.6)
IDF_CAT = math.log(1.6)
# 长度为 3 的文档：1 - b + b * |d| / avgdl = 0.25 + 0.75 * 3 / (10 / 3) = 0.925
NORM_LEN3 = 0.925
# 长度为 4 的文档：0.25 + 0.75 * 4 / (10 / 3) = 1.15
NORM_LEN4 = 1.15


@pytest.fixture
def index() -> BM25Index:
    return BM25Index.build(DOCS, tokenizer=RAW, k1=K1, b=B)


def test_index_statistics(index: BM25Index):
    assert len(index) == 3
    assert index.doc_lengths == [3, 3, 4]
    assert index.avg_doc_length == pytest.approx(10 / 3)
    assert index.postings["cat"] == [(0, 1), (1, 2)]
    assert index.postings["bird"] == [(2, 2)]


def test_idf_matches_hand_computation(index: BM25Index):
    assert index.idf("cat") == pytest.approx(0.470004, abs=1e-6)  # ln(1.6)
    # bird：df = 1，ln(1 + 2.5 / 1.5) = ln(8 / 3)
    assert index.idf("bird") == pytest.approx(0.980829, abs=1e-6)


def test_idf_of_unknown_term_is_zero(index: BM25Index):
    assert index.idf("zebra") == 0.0


def test_idf_stays_positive_for_a_term_in_every_document():
    index = BM25Index.build(["x a", "x b", "x c"], tokenizer=RAW)
    # 经典公式这里是 ln(0.5 / 3.5) < 0；加 1 之后是 ln(1 + 0.5 / 3.5) > 0。
    assert index.idf("x") == pytest.approx(math.log(1 + 0.5 / 3.5))
    assert index.idf("x") > 0


def test_single_term_score_matches_hand_computation(index: BM25Index):
    # d1：tf = 2。ln(1.6) * 2 * 2.5 / (2 + 1.5 * 0.925) = 0.470004 * 5 / 3.3875
    expected_d1 = IDF_CAT * (2 * 2.5) / (2 + 1.5 * NORM_LEN3)
    assert expected_d1 == pytest.approx(0.693733, abs=1e-6)
    assert index.score("cat", 1) == pytest.approx(expected_d1)
    # d0：tf = 1。0.470004 * 2.5 / (1 + 1.3875)
    expected_d0 = IDF_CAT * 2.5 / (1 + 1.5 * NORM_LEN3)
    assert expected_d0 == pytest.approx(0.492151, abs=1e-6)
    assert index.score("cat", 0) == pytest.approx(expected_d0)
    assert index.score("cat", 2) == 0.0


def test_multi_term_query_sums_term_scores(index: BM25Index):
    # "cat dog"：dog 的 df 也是 2，idf 和 cat 相同。
    cat_d1 = IDF_CAT * 5 / (2 + 1.5 * NORM_LEN3)
    dog_d1 = IDF_CAT * 2.5 / (1 + 1.5 * NORM_LEN3)
    dog_d2 = IDF_CAT * 2.5 / (1 + 1.5 * NORM_LEN4)
    cat_d0 = IDF_CAT * 2.5 / (1 + 1.5 * NORM_LEN3)
    results = index.search("cat dog", top_k=3)
    assert [doc for doc, _ in results] == [1, 0, 2]
    assert results[0][1] == pytest.approx(cat_d1 + dog_d1)  # 1.185884
    assert results[1][1] == pytest.approx(cat_d0)  # 0.492151
    assert results[2][1] == pytest.approx(dog_d2)
    # d2 里 dog：ln(1.6) * 2.5 / (1 + 1.5 * 1.15) = 1.175009 / 2.725
    assert results[2][1] == pytest.approx(0.431196, abs=1e-6)


def test_search_agrees_with_score(index: BM25Index):
    for doc_id, score in index.search("cat dog bird", top_k=3):
        assert score == pytest.approx(index.score("cat dog bird", doc_id))


def test_k1_zero_ignores_term_frequency():
    index = BM25Index.build(DOCS, tokenizer=RAW, k1=0.0, b=B)
    # k1 = 0 时公式退化成 idf：出现一次和出现两次得分相同。
    assert index.score("cat", 0) == pytest.approx(IDF_CAT)
    assert index.score("cat", 1) == pytest.approx(IDF_CAT)


def test_term_frequency_saturates(index: BM25Index):
    # d0 和 d1 一样长，d1 里 cat 出现两次：得分更高，但不到两倍。
    once, twice = index.score("cat", 0), index.score("cat", 1)
    assert once < twice < 2 * once


def test_larger_k1_rewards_repetition_more():
    low = BM25Index.build(DOCS, tokenizer=RAW, k1=0.5, b=B)
    high = BM25Index.build(DOCS, tokenizer=RAW, k1=3.0, b=B)
    assert high.score("cat", 1) / high.score("cat", 0) > low.score("cat", 1) / low.score("cat", 0)


def test_b_zero_disables_length_normalisation():
    index = BM25Index.build(DOCS, tokenizer=RAW, k1=K1, b=0.0)
    # dog 在 d1（长 3）和 d2（长 4）里各出现一次；不做长度归一化时得分相同。
    assert index.score("dog", 1) == pytest.approx(index.score("dog", 2))
    assert index.score("dog", 1) == pytest.approx(IDF_CAT * 2.5 / (1 + 1.5))


def test_b_positive_prefers_the_shorter_document(index: BM25Index):
    assert index.score("dog", 1) > index.score("dog", 2)


def test_changing_parameters_does_not_need_a_rebuild(index: BM25Index):
    before = index.score("cat", 1)
    index.k1 = 0.0
    assert index.score("cat", 1) == pytest.approx(IDF_CAT)
    index.k1 = 1.5
    assert index.score("cat", 1) == pytest.approx(before)


def test_unknown_and_empty_queries_return_nothing(index: BM25Index):
    assert index.search("zebra") == []
    assert index.search("") == []


def test_stopword_only_query_returns_nothing():
    index = BM25Index.build(["the cat", "a dog"])  # 默认分词器去停用词
    assert index.search("what is the") == []


def test_repeated_query_terms_count_once(index: BM25Index):
    assert index.search("cat cat cat") == index.search("cat")


def test_top_k_limits_results(index: BM25Index):
    assert len(index.search("cat dog", top_k=1)) == 1
    assert index.search("cat dog", top_k=1)[0][0] == 1


def test_ties_are_broken_by_document_id():
    index = BM25Index.build(["a b", "a b", "a b"], tokenizer=RAW)
    assert [doc for doc, _ in index.search("a", top_k=3)] == [0, 1, 2]


def test_documents_without_any_query_term_are_not_returned(index: BM25Index):
    assert [doc for doc, _ in index.search("bird")] == [2]


def test_empty_corpus_is_searchable():
    index = BM25Index.build([], tokenizer=RAW)
    assert len(index) == 0
    assert index.search("cat") == []
