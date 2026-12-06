"""纠错式检索的单元测试。用 conftest 里的小语料和假模型，不访问网络，不需要 API key。"""

from __future__ import annotations

import math
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from ragqa.agentic import (
    REWRITE_MODEL,
    REWRITE_SYSTEM_PROMPT,
    ClaudeRewriter,
    CorrectiveRetriever,
    Rewrite,
    RewriteError,
    RewriteOutput,
    ScriptedRewriter,
    Trace,
    confidence,
    pick_threshold,
)
from ragqa.data import Passage
from ragqa.eval_agentic import CachedRewriter, Record, auroc, build_report, rank_changes
from ragqa.retriever import Hit
from tests.conftest import FakeEmbedder, FakeReranker, make_retriever

DOCTOR_WHO = 5
# 小语料里没有一个词和“Doctor Who”这一段重合，第一遍检索（只取 2 个候选）找不到它。
QUESTION = "Which police box vehicle does the main character fly?"
REWRITES = {QUESTION: ("TARDIS time machine", "The Doctor travels in a time machine called the TARDIS.")}


def corrective_for(passages: list[Passage], embedder: FakeEmbedder, favourite: str, rewriter, threshold=0.5, **kw):
    reranker = FakeReranker(favourite=favourite)
    retriever = make_retriever(passages, embedder, reranker)
    retriever.rerank_depth = 2
    return CorrectiveRetriever(retriever, rewriter, threshold=threshold, **kw), reranker


def hit(chunk, rerank: float) -> Hit:
    return Hit(chunk, rerank, {"rerank": rerank})


# ---- 置信度 ----


def test_confidence_signals(retriever):
    a, b = retriever.chunks[0], retriever.chunks[1]
    hits = [hit(a, 3.0), hit(b, 1.0)]
    assert confidence(hits, "top1") == 3.0
    assert confidence(hits, "gap") == 2.0
    assert confidence(hits[:1], "gap") == math.inf  # 只有一个候选，谈不上“拿不准”
    assert confidence([], "top1") == -math.inf  # 什么都没找到，一定触发
    with pytest.raises(ValueError):
        confidence(hits, "entropy")  # type: ignore[arg-type]


def test_needs_a_reranker(retriever):
    with pytest.raises(ValueError):
        CorrectiveRetriever(retriever, ScriptedRewriter(), threshold=0.0)


# ---- 触发与不触发 ----


def test_confident_first_pass_is_returned_unchanged(passages, embedder):
    rewriter = ScriptedRewriter(REWRITES)
    corrective, _ = corrective_for(passages, embedder, "oxygen", rewriter)
    result = corrective.retrieve("Who discovered oxygen?", top_k=2)
    assert not result.trace.triggered
    assert result.trace.confidence == 1.0
    assert rewriter.calls == []  # 不触发就不调用改写器（不花钱）
    plain = corrective.retriever.retrieve("Who discovered oxygen?", top_k=2, mode="hybrid", rerank=True)
    assert [h.chunk.chunk_id for h in result.hits] == [h.chunk.chunk_id for h in plain]
    assert result.trace.queries == ["Who discovered oxygen?"]
    assert result.trace.extra_ms == 0.0


def test_low_confidence_rewrites_and_finds_the_missing_passage(passages, embedder):
    rewriter = ScriptedRewriter(REWRITES)
    corrective, reranker = corrective_for(passages, embedder, "TARDIS", rewriter)
    first = corrective.first_pass(QUESTION)
    assert DOCTOR_WHO not in [h.chunk.pid for h in first]  # 前提：第一遍没找到

    result = corrective.retrieve(QUESTION, top_k=3)
    trace = result.trace
    assert trace.triggered and trace.confidence == 0.0
    assert rewriter.calls == [QUESTION]
    assert trace.queries == [QUESTION, *REWRITES[QUESTION]]
    assert result.hits[0].chunk.pid == DOCTOR_WHO
    assert result.hits[0].scores["rerank"] == 1.0
    assert trace.new_candidates >= 1
    assert trace.extra_ms >= trace.correction_ms > 0.0
    # 最后一步用原问题重排，不用改写后的查询。
    assert all(query == QUESTION for query, _ in reranker.calls)


def test_only_new_candidates_are_rescored(passages, embedder):
    corrective, reranker = corrective_for(passages, embedder, "TARDIS", ScriptedRewriter(REWRITES))
    corrective.retrieve(QUESTION, top_k=3)
    first_texts, second_texts = reranker.calls[0][1], reranker.calls[1][1]
    assert len(reranker.calls) == 2
    assert not set(first_texts) & set(second_texts)


def test_original_top_k_stays_in_the_pool(passages, embedder):
    # 融合池只留 1 个块时，第一遍的前 top_k 个也不会被挤出去。
    corrective, _ = corrective_for(passages, embedder, "TARDIS", ScriptedRewriter(REWRITES), pool_size=1)
    first = [h.chunk.chunk_id for h in corrective.first_pass(QUESTION)]
    result = corrective.retrieve(QUESTION, top_k=3)
    ids = [h.chunk.chunk_id for h in result.hits]
    assert set(first[:2]) <= set(ids)
    assert len(ids) == len(set(ids))


def test_rewrite_failure_falls_back_to_the_first_pass(passages, embedder):
    corrective, _ = corrective_for(passages, embedder, "TARDIS", ScriptedRewriter(fail=True))
    result = corrective.retrieve(QUESTION, top_k=2)
    assert result.trace.triggered
    assert result.trace.error and result.trace.error.startswith("api")
    assert [h.chunk.chunk_id for h in result.hits] == [h.chunk.chunk_id for h in result.first_pass[:2]]


def test_gap_signal_triggers_on_ties(passages, embedder):
    # 两个候选的重排分数都是 0：第一名和第二名分不出高下，gap = 0 < 阈值。
    rewriter = ScriptedRewriter(REWRITES)
    corrective, _ = corrective_for(passages, embedder, "TARDIS", rewriter, threshold=0.1, signal="gap")
    assert corrective.retrieve(QUESTION, top_k=2).trace.triggered


def test_trace_to_dict():
    trace = Trace(True, 0.1, "top1", 0.5, ["q"], first_pass_ms=10.0, rewrite_ms=5.0, correction_ms=2.0)
    data = trace.to_dict()
    assert data["extra_ms"] == 7.0 and data["triggered"] and data["queries"] == ["q"]


# ---- 阈值选择 ----


def test_pick_threshold_prefers_the_best_score_then_fewer_triggers():
    conf = [0.1, 0.2, 5.0, 6.0]
    base = [0.0, 0.5, 1.0, 1.0]
    corrected = [1.0, 0.5, 0.0, 1.0]  # 只有置信度最低的那题被纠错救回来，置信度高的题纠错反而变差
    threshold, table = pick_threshold(conf, base, corrected)
    # 阈值放在 0.1 之上、0.2 之下就够了；把 0.2 也包进来分数不变但触发更多。
    assert 0.1 < threshold <= 0.2
    best = next(row for row in table if row["threshold"] == threshold)
    assert best["score"] == pytest.approx(0.875) and best["trigger_rate"] == 0.25
    assert table[0]["threshold"] == -math.inf and table[-1]["threshold"] == math.inf


def test_pick_threshold_never_triggers_when_correction_never_helps():
    threshold, _ = pick_threshold([1.0, 2.0], [1.0, 1.0], [1.0, 0.5])
    assert threshold == -math.inf


def test_pick_threshold_checks_lengths():
    with pytest.raises(ValueError):
        pick_threshold([1.0], [1.0, 1.0], [1.0])


# ---- 评测脚本里的纯函数 ----


def record(qid: str, gold: int, base: list[int], corrected: list[int], conf: float) -> Record:
    return Record(
        qid=qid, question=qid, gold_pid=gold, base_pids=base, corrected_pids=corrected,
        confidence={"top1": conf, "gap": conf}, first_ms=100.0, rewrite_ms=50.0, correction_ms=10.0,
        new_candidates=1, rewrite={"keyword_query": "k", "hypothetical_passage": "p"}, error=None,
        input_tokens=700, output_tokens=200,
    )


def test_record_uses_corrected_result_only_when_triggered():
    r = record("q", 1, [2, 1], [1, 2], conf=0.0)
    assert r.pids("top1", 0.5) == [1, 2] and r.latency("top1", 0.5) == 160.0
    assert r.pids("top1", -1.0) == [2, 1] and r.latency("top1", -1.0) == 100.0


def test_rank_changes_counts_fixes_and_breaks():
    records = [record("a", 1, [2, 1], [1, 2], 0.0), record("b", 1, [1, 2], [2, 1], 0.0), record("c", 1, [1], [1], 9.0)]
    changes = rank_changes(records, "top1", 1.0)
    assert changes == {"better": 1, "worse": 1, "top1_fixed": 1, "top1_broken": 1}


def test_build_report_splits_hard_and_easy():
    tune_records = [record("t1", 1, [2, 1], [1, 2], 0.0), record("t2", 1, [1, 2], [2, 1], 5.0)]
    eval_records = [record("e1", 1, [2, 1], [1, 2], 0.0), record("e2", 1, [1, 2], [1, 2], 5.0)]
    report = build_report(tune_records, eval_records, {"new_calls": 0})
    assert 0.0 < report["tuning"]["threshold"] <= 5.0  # 只纠错置信度低的那题
    hard = report["eval"]["hard"]
    assert next(iter(hard.values()))["questions"] == 1
    corrective = [row for name, row in report["eval"]["all"].items() if name.startswith("corrective")][0]
    assert corrective["recall@1"] == 1.0 and corrective["trigger_rate"] == 0.5
    assert corrective["input_tokens"] == 700  # 只算被触发的那一题
    assert report["eval"]["trigger_diagnostics"]["auroc"] == 1.0
    assert report["usage"]["rewrites"] == 4


def test_auroc():
    assert auroc([0.0, 1.0], [2.0, 3.0]) == 1.0
    assert auroc([1.0], [1.0]) == 0.5
    assert math.isnan(auroc([], [1.0]))


def test_cached_rewriter_calls_once_and_keeps_usage(tmp_path):
    inner = ScriptedRewriter({"q": ("kw", "passage")})
    path = tmp_path / "cache.jsonl"
    cached = CachedRewriter(inner, path)
    first = cached.rewrite("q")
    second = cached.rewrite("q")
    assert inner.calls == ["q"] and cached.new_calls == 1
    assert first == second and first.keyword_query == "kw"
    # 重新打开缓存文件：不再调用内层改写器。
    reopened = CachedRewriter(ScriptedRewriter(fail=True), path)
    assert reopened.rewrite("q").hypothetical_passage == "passage"


def test_cached_rewriter_does_not_cache_failures(tmp_path):
    cached = CachedRewriter(ScriptedRewriter(fail=True), tmp_path / "c.jsonl")
    with pytest.raises(RewriteError):
        cached.rewrite("q")
    assert cached.entries == {} and cached.new_calls == 1


# ---- ClaudeRewriter（假客户端） ----


def fake_response(parsed=None, stop_reason="end_turn", input_tokens=700, output_tokens=180):
    return SimpleNamespace(
        parsed_output=parsed,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


class FakeClient:
    def __init__(self, result) -> None:
        self.calls: list[dict] = []
        self._result = result
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def output(keyword="Tesla birth year Smiljan", passage="Tesla was born in 1856.") -> RewriteOutput:
    return RewriteOutput(keyword_query=keyword, hypothetical_passage=passage)


def test_claude_rewriter_request_and_usage():
    client = FakeClient(fake_response(output("  kw  ", " passage ")))
    rewriter = ClaudeRewriter(client=client)
    result = rewriter.rewrite("When was <b>Tesla</b> born?")
    (call,) = client.calls
    assert call["model"] == REWRITE_MODEL == "claude-haiku-5-5"
    assert call["output_format"] is RewriteOutput
    assert call["system"] == REWRITE_SYSTEM_PROMPT
    assert call["output_config"] == {"effort": "low"}
    assert "fallbacks" not in call  # Haiku 没有服务端回退
    content = call["messages"][0]["content"]
    assert "&lt;b&gt;Tesla&lt;/b&gt;" in content and "<b>" not in content  # 外部输入被转义
    assert result.keyword_query == "kw" and result.hypothetical_passage == "passage"
    assert (result.input_tokens, result.output_tokens) == (700, 180)
    assert rewriter.usage == {"calls": 1, "input_tokens": 700, "output_tokens": 180}
    assert rewriter.name == "claude:claude-haiku-5-5"


@pytest.mark.parametrize(
    ("response", "kind"),
    [
        (fake_response(stop_reason="refusal"), "refusal"),
        (fake_response(stop_reason="max_tokens"), "truncated"),
        (fake_response(parsed=None), "invalid_output"),
        (fake_response(output("", " ")), "invalid_output"),
    ],
)
def test_claude_rewriter_unusable_output(response, kind):
    rewriter = ClaudeRewriter(client=FakeClient(response))
    with pytest.raises(RewriteError) as info:
        rewriter.rewrite("q")
    assert info.value.kind == kind
    assert rewriter.usage["calls"] == 1  # 用不上的调用也计费，照样记账


def _status_error(cls, status: int):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx2.Response(status, request=request), body=None)


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (_status_error(anthropic.AuthenticationError, 401), "credentials"),
        (_status_error(anthropic.RateLimitError, 429), "rate_limit"),
        (_status_error(anthropic.InternalServerError, 500), "api"),
        (anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com")), "connection"),
        (TypeError("Could not resolve authentication method"), "credentials"),
    ],
)
def test_claude_rewriter_api_errors(error, kind):
    with pytest.raises(RewriteError) as info:
        ClaudeRewriter(client=FakeClient(error)).rewrite("q")
    assert info.value.kind == kind


def test_claude_rewriter_failure_does_not_break_retrieval(passages, embedder):
    client = FakeClient(_status_error(anthropic.RateLimitError, 429))
    corrective, _ = corrective_for(passages, embedder, "TARDIS", ClaudeRewriter(client=client))
    result = corrective.retrieve(QUESTION, top_k=2)
    assert result.trace.error and result.trace.error.startswith("rate_limit")
    assert len(result.hits) == 2


def test_rewrite_is_a_plain_value():
    assert Rewrite("a", "b") == Rewrite("a", "b", 0.0, 0, 0)
