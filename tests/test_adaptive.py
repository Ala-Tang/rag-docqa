"""自适应路由 RAG 的单元测试。小语料 + 假模型 + 假客户端，不访问网络，不需要 API key。"""

from __future__ import annotations

from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from ragqa.adaptive import (
    HAIKU,
    AdaptiveRAG,
    AnswerGenerator,
    ClaudeRouter,
    DecomposeOutput,
    Decomposer,
    LLMError,
    RouteDecision,
    RouteOutput,
    RuleRouter,
    ShortAnswer,
    Step,
    StructuredLLM,
    Trace,
    Verifier,
    VerifyOutput,
    merge_round_robin,
    outlet_aliases,
)
from ragqa.chunking import Chunk
from ragqa.eval_adaptive import Item, Result, compose, is_correct, router_summary, system_summary
from ragqa.multihop_data import (
    Article,
    Evidence,
    MultiHopQuery,
    article_chunks,
    gold_chunk_ids,
    stratified_sample,
)
from ragqa.retriever import Hit
from tests.conftest import FakeReranker, make_retriever

# ---- 假客户端 ----


def response(parsed, stop_reason="end_turn", input_tokens=100, output_tokens=20):
    return SimpleNamespace(
        parsed_output=parsed,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


class FakeClient:
    """按 output_format 分派：每种结构化输出各给一个回答函数。记录每次调用的参数。"""

    def __init__(self, handlers: dict) -> None:
        self.handlers = handlers
        self.calls: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        handler = self.handlers[kwargs["output_format"]]
        result = handler(kwargs) if callable(handler) else handler
        if isinstance(result, Exception):
            raise result
        return result

    def count(self, schema) -> int:
        return sum(call["output_format"] is schema for call in self.calls)


def llm_with(handlers: dict, cache_path=None) -> tuple[StructuredLLM, FakeClient]:
    client = FakeClient(handlers)
    return StructuredLLM(client=client, cache_path=cache_path), client


def status_error(cls, status: int):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx2.Response(status, request=request), body=None)


def default_handlers(answer="Joseph Priestley", citations=(1,), subs=("Who discovered oxygen?", "When was Tesla born?"), supported=True):
    return {
        RouteOutput: response(RouteOutput(route="multi_hop", reason="needs two articles")),
        DecomposeOutput: response(DecomposeOutput(sub_questions=list(subs))),
        ShortAnswer: response(ShortAnswer(answerable=bool(answer), answer=answer, citations=list(citations))),
        VerifyOutput: response(VerifyOutput(supported=supported, reason="checked")),
    }


@pytest.fixture
def reranked(passages, embedder):
    return make_retriever(passages, embedder, FakeReranker(favourite="oxygen"))


def build(reranked, handlers=None, **kw):
    llm, client = llm_with(handlers or default_handlers())
    rag = AdaptiveRAG(reranked, Decomposer(llm), AnswerGenerator(llm), **kw)
    return rag, llm, client


# ---- StructuredLLM ----


def test_structured_llm_request_and_cache(tmp_path):
    path = tmp_path / "cache.jsonl"
    llm, client = llm_with(default_handlers(), cache_path=path)
    first = llm.call("answer", "sys", "user", ShortAnswer)
    (call,) = client.calls
    assert call["model"] == HAIKU == "claude-haiku-5-5"
    assert call["output_format"] is ShortAnswer and call["output_config"] == {"effort": "low"}
    assert "fallbacks" not in call
    assert not first.cached and llm.spent == {"calls": 1, "input_tokens": 100, "output_tokens": 20}
    # 同样的请求第二次走缓存：不调用客户端，但 token 和耗时照记。
    second = llm.call("answer", "sys", "user", ShortAnswer)
    assert second.cached and len(client.calls) == 1
    assert (second.input_tokens, second.output_tokens) == (100, 20) and second.parsed == first.parsed
    # 重新打开缓存文件也能命中。
    reopened, other = llm_with({}, cache_path=path)
    assert reopened.call("answer", "sys", "user", ShortAnswer).cached and other.calls == []
    # 提示词变了就是新请求。
    llm.call("answer", "sys", "another user", ShortAnswer)
    assert len(client.calls) == 2


@pytest.mark.parametrize(
    ("result", "kind"),
    [
        (response(None, stop_reason="refusal"), "refusal"),
        (response(None, stop_reason="max_tokens"), "truncated"),
        (response(None), "invalid_output"),
        (status_error(anthropic.RateLimitError, 429), "rate_limit"),
        (status_error(anthropic.AuthenticationError, 401), "credentials"),
        (TypeError("Could not resolve authentication method"), "credentials"),
    ],
)
def test_structured_llm_errors(result, kind):
    llm, _ = llm_with({ShortAnswer: result})
    with pytest.raises(LLMError) as info:
        llm.call("answer", "s", "u", ShortAnswer)
    assert info.value.kind == kind


def test_failed_calls_are_not_cached(tmp_path):
    llm, client = llm_with({ShortAnswer: response(None, stop_reason="refusal")}, cache_path=tmp_path / "c.jsonl")
    for _ in range(2):
        with pytest.raises(LLMError):
            llm.call("answer", "s", "u", ShortAnswer)
    assert len(client.calls) == 2 and llm.spent["calls"] == 2  # 失败的调用也计费


# ---- 路由器 ----


def test_outlet_aliases():
    assert "The Independent" in outlet_aliases("The Independent - Life and Style")
    assert "BBC" in outlet_aliases("BBC News - Technology")
    assert "Yahoo" not in outlet_aliases("Yahoo News")
    assert "The Roar" in outlet_aliases("The Roar | Sports Writers Blog")


@pytest.mark.parametrize(
    ("question", "route"),
    [
        ("Who discovered oxygen?", "single"),
        ("What did the Times of India report about the film festival?", "refuse"),
        ("Did TechCrunch and The Verge report the same launch date?", "multi"),
        ("Was the trial reported before the verdict?", "multi"),
        ("Which company " + "really " * 30 + "did it?", "multi"),
        ("What did the BBC say about the award?", "single"),  # BBC 在语料目录里，不拒答
    ],
)
def test_rule_router(question, route):
    router = RuleRouter({"TechCrunch", "The Verge", "BBC News - Entertainment & Arts"})
    decision = router.route(question)
    assert decision.route == route
    assert decision.api_calls == 0 and decision.input_tokens == 0


def test_claude_router_maps_routes_and_escapes():
    llm, client = llm_with({RouteOutput: response(RouteOutput(route="not_answerable", reason="unknown outlet"))})
    decision = ClaudeRouter(llm, "CATALOGUE TEXT").route("Is <b>this</b> in the corpus?")
    assert decision.route == "refuse" and decision.api_calls == 1 and decision.input_tokens == 100
    call = client.calls[0]
    assert "CATALOGUE TEXT" in call["system"]
    assert "&lt;b&gt;" in call["messages"][0]["content"]


# ---- 拆题、生成、检查 ----


def test_decomposer_strips_and_caps():
    llm, _ = llm_with({DecomposeOutput: response(DecomposeOutput(sub_questions=[" a ", "", "b", "c", "d", "e"]))})
    subs, _ = Decomposer(llm).decompose("q")
    assert subs == ["a", "b", "c", "d"]


def test_decomposer_rejects_empty():
    llm, _ = llm_with({DecomposeOutput: response(DecomposeOutput(sub_questions=[" "]))})
    with pytest.raises(LLMError):
        Decomposer(llm).decompose("q")


def test_answer_generator_filters_citations_and_skips_empty_context():
    from ragqa.generate import ContextPassage

    llm, client = llm_with({ShortAnswer: response(ShortAnswer(answerable=True, answer=" Yes ", citations=[1, 7]))})
    gen = AnswerGenerator(llm)
    answer, _ = gen.generate("q", [ContextPassage(1, "t", "x")])
    assert answer.answer == "Yes" and answer.citations == [1]
    empty, result = gen.generate("q", [])
    assert not empty.answerable and result is None and len(client.calls) == 1


def test_merge_round_robin_takes_each_lists_head_first(reranked):
    c = reranked.chunks
    a = [Hit(c[0], 1.0), Hit(c[1], 0.9)]
    b = [Hit(c[2], 1.0), Hit(c[0], 0.8), Hit(c[3], 0.5)]
    merged = merge_round_robin([a, b], limit=3)
    assert [h.chunk.chunk_id for h in merged] == [0, 2, 1]
    assert len(merge_round_robin([a, b], limit=10)) == 4


# ---- 三条路线 ----


def test_single_route(reranked):
    rag, _, client = build(reranked)
    trace = rag.answer("Who discovered oxygen?", route="single")
    assert [s.stage for s in trace.steps] == ["retrieve", "generate"]
    assert trace.api_calls == 1 and trace.input_tokens == 100
    assert trace.answer == "Joseph Priestley" and not trace.refused
    assert len(trace.context_chunk_ids) == rag.single_k
    retrieve = trace.steps[0]
    assert retrieve.query == "Who discovered oxygen?" and len(retrieve.scores) == len(retrieve.chunk_ids)
    assert client.count(DecomposeOutput) == 0


def test_multi_route_retrieves_per_sub_question(reranked):
    rag, _, client = build(reranked, per_sub=2, max_context=3)
    trace = rag.answer("Who discovered oxygen and when was Tesla born?", route="multi")
    stages = [s.stage for s in trace.steps]
    assert stages == ["decompose", "retrieve", "retrieve", "retrieve", "generate"]
    assert trace.sub_questions == ["Who discovered oxygen?", "When was Tesla born?"]
    # 原问题加两个子问题，各检索一次。
    assert [s.query for s in trace.steps if s.stage == "retrieve"][1:] == trace.sub_questions
    assert len(trace.context_chunk_ids) <= 3 and len(set(trace.context_chunk_ids)) == len(trace.context_chunk_ids)
    assert trace.api_calls == 2


def test_refuse_route_does_no_retrieval(reranked):
    llm, client = llm_with({RouteOutput: response(RouteOutput(route="not_answerable", reason="outlet missing"))})
    rag = AdaptiveRAG(reranked, Decomposer(llm), AnswerGenerator(llm))
    trace = rag.answer("What did Reuters say?", router=ClaudeRouter(llm, "cat"))
    assert trace.refused and trace.refusal_reason == "router"
    assert [s.stage for s in trace.steps] == ["route"] and trace.api_calls == 1
    assert trace.context_chunk_ids == []


def test_router_failure_falls_back_to_single(reranked):
    handlers = default_handlers()
    handlers[RouteOutput] = status_error(anthropic.RateLimitError, 429)
    rag, llm, _ = build(reranked, handlers)
    trace = rag.answer("Who discovered oxygen?", router=ClaudeRouter(llm, "cat"))
    assert trace.route == "single" and trace.fallback == "router_error:rate_limit"
    assert not trace.refused


def test_decompose_failure_falls_back_to_single_retrieval(reranked):
    handlers = default_handlers()
    handlers[DecomposeOutput] = response(None, stop_reason="max_tokens")
    rag, _, _ = build(reranked, handlers)
    trace = rag.answer("q about oxygen", route="multi")
    assert trace.fallback == "decompose_error:truncated"
    assert [s.stage for s in trace.steps] == ["decompose", "retrieve", "generate"]
    assert not trace.refused


def test_generator_refusal_and_error(reranked):
    rag, _, _ = build(reranked, default_handlers(answer=""))
    trace = rag.answer("q", route="single")
    assert trace.refused and trace.refusal_reason == "generator"
    handlers = default_handlers()
    handlers[ShortAnswer] = status_error(anthropic.InternalServerError, 500)
    rag, _, _ = build(reranked, handlers)
    trace = rag.answer("q", route="single")
    assert trace.refused and trace.refusal_reason == "error:api"


def test_answer_needs_router_or_route(reranked):
    rag, _, _ = build(reranked)
    with pytest.raises(ValueError):
        rag.answer("q")
    with pytest.raises(ValueError):
        rag.answer("q", route="zigzag")


# ---- 忠实性兜底 ----


def test_verify_keeps_supported_answers(reranked):
    rag, llm, _ = build(reranked)
    trace = rag.answer("Who discovered oxygen?", route="single")
    rag.verify(trace, Verifier(llm))
    assert trace.fallback is None and trace.answer == "Joseph Priestley"
    assert trace.steps[-1].stage == "verify" and trace.api_calls == 2


def test_verify_replaces_unsupported_answers_with_extractive(reranked):
    rag, llm, _ = build(reranked, default_handlers(supported=False))
    trace = rag.answer("Who discovered oxygen?", route="single")
    rag.verify(trace, Verifier(llm))
    assert trace.fallback == "unsupported: checked"
    assert "Priestley" in trace.answer and trace.answer != "Joseph Priestley"  # 换成了原文里的一句话


def test_verify_without_citations_skips_the_checker(reranked):
    rag, llm, client = build(reranked, default_handlers(citations=()))
    trace = rag.answer("Who discovered oxygen?", route="single")
    rag.verify(trace, Verifier(llm))
    assert trace.fallback == "unsupported: no valid citation"
    assert client.count(VerifyOutput) == 0


def test_trace_to_dict_totals():
    trace = Trace("q", "single", "r", "rule", steps=[Step("retrieve", 5.0), Step("generate", 10.0, input_tokens=3, output_tokens=2, api_call=True)])
    data = trace.to_dict()
    assert data["latency_ms"] == 15.0 and data["api_calls"] == 1 and data["refused"] is True


# ---- 数据集处理 ----


def article(pid: int, body: str) -> Article:
    return Article(pid, f"Title {pid}", "TechCrunch", "2023-10-07T00:00:00+00:00", f"u{pid}", body)


def test_article_chunks_have_header_and_body_offsets():
    body = "One sentence here. Two sentence here. Three sentence here. Four sentence here."
    chunks = article_chunks([article(0, body)], window=2, overlap=1)
    assert chunks[0].text.startswith("TechCrunch | 2023-10-07 | Title 0\n")
    assert body[chunks[0].start : chunks[0].end] == chunks[0].text.split("\n", 1)[1]
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))


def test_gold_chunks_overlap_the_fact():
    body = "One sentence here. Two sentence here. Three sentence here. Four sentence here."
    chunks = article_chunks([article(0, body)], window=2, overlap=0)
    fact = "Three sentence here."
    start = body.find(fact)
    query = MultiHopQuery("q", "?", "Yes", "comparison_query", (Evidence(0, fact, start, start + len(fact)),))
    by_pid = {0: chunks}
    gold = gold_chunk_ids(query, by_pid)
    assert gold == {c.chunk_id for c in chunks if fact in c.text}


def test_stratified_sample_is_balanced_and_disjoint():
    queries = [MultiHopQuery(f"q{i}", "?", "a", t, ()) for i in range(40) for t in ("comparison_query", "inference_query", "temporal_query", "null_query")]
    first = stratified_sample(queries, 3, seed=0, offset=0)
    second = stratified_sample(queries, 3, seed=0, offset=3)
    assert len(first) == 12 and all(sum(q.qtype == t for q in first) == 3 for t in {q.qtype for q in queries})
    assert not {id(q) for q in first} & {id(q) for q in second}


# ---- 评测脚本里的纯函数 ----


def item(answers, pool="multihop", expected="multi") -> Item:
    return Item(pool, "q", "question", tuple(answers), "comparison_query", expected)


def answered(text: str) -> Trace:
    return Trace("q", "single", "", "fixed", answer=text, answerable=True)


def refused() -> Trace:
    return Trace("q", "single", "", "fixed")


def test_is_correct_rules():
    assert is_correct(item(["Yes"]), answered("yes"))
    assert not is_correct(item(["Yes"]), answered("No, not really yes"))
    assert is_correct(item(["Sam Bankman-Fried"]), answered("Sam Bankman-Fried, the FTX founder"))
    assert not is_correct(item(["Sam Bankman-Fried"]), answered("Bankman"))
    assert not is_correct(item(["Google"]), refused())
    assert is_correct(item(["Insufficient information."], expected="refuse"), refused())
    assert not is_correct(item(["Insufficient information."], expected="refuse"), answered("Google"))
    assert is_correct(item(["1963", "in 1963"], pool="squad", expected="single"), answered("It first aired in 1963"))


def test_compose_adds_the_route_step():
    paths = {
        "single": Trace("q", "single", "fixed route", "fixed", steps=[Step("retrieve", 5.0)], answer="a", answerable=True),
        "multi": Trace("q", "multi", "fixed route", "fixed", steps=[Step("decompose", 9.0, api_call=True)]),
    }
    decision = RouteDecision("single", "short", "claude:x", latency_ms=2.0, input_tokens=50, output_tokens=5, api_calls=1)
    trace = compose(decision, paths, "q")
    assert trace.route == "single" and trace.router == "claude:x"
    assert [s.stage for s in trace.steps] == ["route", "retrieve"] and trace.input_tokens == 50
    assert [s.stage for s in paths["single"].steps] == ["retrieve"]  # 原来的结果没被改
    refuse = compose(RouteDecision("refuse", "missing", "rule"), paths, "q")
    assert refuse.refused and refuse.refusal_reason == "router" and refuse.api_calls == 0


def test_summaries():
    results = []
    for gold, expected, trace, route in (
        (["Yes"], "multi", answered("Yes"), "multi"),
        (["Insufficient information."], "refuse", answered("No"), "multi"),
        (["1963"], "single", answered("1963"), "single"),
    ):
        it = item(gold, pool="squad" if expected == "single" else "multihop", expected=expected)
        decisions = {"llm": RouteDecision(route, "", "llm")}
        results.append(Result(it, decisions, {}, {"always-single": trace}))
    summary = system_summary(results, "always-single")
    assert summary["accuracy"] == pytest.approx(2 / 3)
    assert summary["null_refusal_rate"] == 0.0 and summary["false_refusal_rate"] == 0.0
    routers = router_summary(results, "llm")
    assert routers["accuracy"] == pytest.approx(2 / 3)
    assert routers["confusion"]["refuse"] == {"multi": 1}


def test_chunk_type_is_shared():
    # MultiHop 的块和 SQuAD 的块是同一种 Chunk，检索器不用改。
    assert article_chunks([article(0, "A b. C d.")])[0].__class__ is Chunk
