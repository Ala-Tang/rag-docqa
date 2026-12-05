from __future__ import annotations

import pytest

from ragqa.data import Question
from ragqa.evaluate import (
    SYSTEMS,
    QueryRun,
    evaluate_answers,
    render_markdown,
    run_system,
    summarize_retrieval,
)
from ragqa.generate import Answer, ContextPassage, ExtractiveGenerator, refusal
from ragqa.pipeline import to_context
from ragqa.retriever import Retriever
from tests.conftest import TINY_CORPUS

QUESTIONS = [
    Question("q1", "Who discovered oxygen?", ("Joseph Priestley", "Priestley"), gold_pid=2),
    Question("q2", "What is the capital of Poland?", ("Warsaw",), gold_pid=1),
    Question("q3", "When was Tesla born?", ("1856", "in 1856"), gold_pid=3),
]


def test_systems_cover_the_four_configurations():
    assert SYSTEMS == {
        "bm25": ("bm25", False),
        "dense": ("dense", False),
        "hybrid": ("hybrid", False),
        "hybrid+rerank": ("hybrid", True),
    }


def test_summary_matches_hand_computation():
    # 两个问题：标准段落一个排第 1，一个排第 3。
    questions = [Question("a", "?", (), gold_pid=5), Question("b", "?", (), gold_pid=7)]
    runs = [QueryRun([5, 1, 2], 2.0, []), QueryRun([1, 2, 7], 4.0, [])]
    summary = summarize_retrieval(questions, runs)
    assert summary["questions"] == 2
    assert summary["recall@1"] == 0.5
    assert summary["recall@5"] == 1.0
    assert summary["recall@10"] == 1.0
    assert summary["mrr@10"] == pytest.approx((1 + 1 / 3) / 2)
    assert summary["latency_ms"] == {"mean": 3.0, "p50": 2.0, "p95": 4.0}
    low, high = summary["recall@1_ci95"]
    assert low < 0.5 < high


def test_run_system_on_the_tiny_index(retriever: Retriever):
    runs = run_system(retriever, QUESTIONS, "hybrid", False, top_k=3, fetch_k=3)
    assert len(runs) == 3
    assert [run.pids[0] for run in runs] == [2, 1, 3]
    assert all(len(run.pids) == 3 and run.latency_ms >= 0 for run in runs)
    summary = summarize_retrieval(QUESTIONS, runs)
    assert summary["recall@1"] == 1.0
    assert summary["mrr@10"] == 1.0


def test_bm25_run_can_miss(retriever: Retriever):
    # 问题里没有任何词出现在标准段落里：BM25 找不到，Recall 应该是 0 而不是报错。
    questions = [Question("q", "Which metropolis is the Polish seat of government?", ("Warsaw",), gold_pid=1)]
    runs = run_system(retriever, questions, "bm25", False)
    assert summarize_retrieval(questions, runs)["recall@10"] == 0.0


def test_evaluate_answers_with_the_extractive_baseline(retriever: Retriever):
    runs = run_system(retriever, QUESTIONS, "hybrid", False, top_k=3, fetch_k=3)
    contexts = [to_context(run.hits) for run in runs]
    result = evaluate_answers(ExtractiveGenerator(), QUESTIONS, contexts)
    assert result["questions"] == 3
    assert result["refused"] == 0.0
    # q1 -> "Joseph Priestley"，q3 -> "1856"，都和标准答案完全一致；
    # q2 抽出来的是 "Warsaw is the capital of Poland." 里去掉问题词之后剩下的 "Warsaw"。
    assert result["em"] == 1.0
    assert result["f1"] == 1.0


def test_refusals_count_as_wrong_answers():
    class AlwaysRefuses:
        name = "refuser"

        def generate(self, question, passages):
            return refusal(self.name)

    result = evaluate_answers(AlwaysRefuses(), QUESTIONS, [[], [], []])
    ci = result.pop("contains_ci95")
    assert result == {"em": 0.0, "f1": 0.0, "contains": 0.0, "refused": 1.0, "questions": 3}
    assert ci[0] == 0.0


def test_full_sentence_answer_counts_as_contained():
    from ragqa.metrics import contains_answer

    assert contains_answer("Tesla had an older brother named Dane [1].", ["Dane"]) == 1.0
    assert contains_answer("No idea.", ["Dane"]) == 0.0
    assert contains_answer("", ["Dane"]) == 0.0


def test_partial_answers_get_partial_f1():
    class FixedAnswer:
        name = "fixed"

        def generate(self, question, passages):
            return Answer("Joseph Priestley of England", (1,), False, self.name)

    context = [[ContextPassage(1, *TINY_CORPUS[2])]]
    result = evaluate_answers(FixedAnswer(), QUESTIONS[:1], context)
    assert result["em"] == 0.0
    # 预测 4 个词，标准答案 "Joseph Priestley" 2 个词，重合 2 个：P = 0.5，R = 1，F1 = 2/3
    assert result["f1"] == pytest.approx(2 / 3)


def test_markdown_report_contains_command_and_one_row_per_system(retriever: Retriever):
    runs = run_system(retriever, QUESTIONS, "bm25", False)
    report = {
        "command": "uv run python -m ragqa.evaluate --sample 3",
        "config": {
            "name": "eval", "questions": 3, "total_questions": 3, "seed": 0, "offset": 0,
            "passages": 6, "index": "paragraph", "chunks": 6, "qa_top_k": 5,
            "bm25": {"k1": 1.0, "b": 0.75}, "rrf_k": 1, "fusion_depth": 50, "rerank_depth": 20,
        },
        "retrieval": {"bm25": summarize_retrieval(QUESTIONS, runs)},
        "answers": [{"generator": "extractive-span", "context": "bm25", "em": 0.5, "f1": 0.75, "refused": 0.0}],
    }
    text = render_markdown(report)
    assert "`uv run python -m ragqa.evaluate --sample 3`" in text
    assert "| bm25 | 1.000 | 1.000 | 1.000 | 1.000 |" in text
    assert "| extractive-span | bm25 | 0.500 | 0.750 | 0.000 |" in text
    assert "Wilson" in text
