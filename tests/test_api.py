"""HTTP 接口的测试：用内存里的小索引和假的向量模型，不加载任何模型文件。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ragqa.api import create_app
from ragqa.data import Passage
from ragqa.generate import REFUSAL_TEXT, ExtractiveGenerator
from ragqa.llm import GenerationError
from ragqa.pipeline import RagPipeline
from tests.conftest import FakeEmbedder, FakeReranker, make_retriever


@pytest.fixture
def client(pipeline: RagPipeline) -> TestClient:
    return TestClient(create_app(pipeline))


def test_health(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "chunks": 6,
        "embedder": "fake-hashing-embedder",
        "reranker": None,
        "generator": "extractive-span",
    }


def test_ask_returns_answer_passages_and_timing(client: TestClient):
    response = client.post("/ask", json={"question": "Who discovered oxygen?", "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Joseph Priestley"
    assert body["evidence"] == "Joseph Priestley discovered oxygen in 1774."
    assert body["refused"] is False
    assert body["citations"] == [1]
    assert body["mode"] == "hybrid"
    assert body["reranked"] is False
    assert body["generator"] == "extractive-span"
    assert [p["number"] for p in body["passages"]] == [1, 2, 3]
    assert body["passages"][0]["title"] == "Oxygen"
    assert [p["cited"] for p in body["passages"]] == [True, False, False]
    assert set(body["timing_ms"]) == {"retrieve", "generate", "total"}
    assert body["timing_ms"]["total"] >= body["timing_ms"]["retrieve"] >= 0


def test_passages_carry_scores(client: TestClient):
    body = client.post("/ask", json={"question": "Who discovered oxygen?"}).json()
    top = body["passages"][0]
    assert top["score"] == top["scores"]["rrf"]
    assert {"bm25", "dense"} <= set(top["scores"])
    scores = [p["score"] for p in body["passages"]]
    assert scores == sorted(scores, reverse=True)


def test_top_k_defaults_to_five(client: TestClient):
    body = client.post("/ask", json={"question": "Who discovered oxygen?"}).json()
    assert len(body["passages"]) == 5


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_every_mode_works(client: TestClient, mode: str):
    response = client.post("/ask", json={"question": "Tesla induction motor", "mode": mode, "top_k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == mode
    assert body["passages"][0]["title"] == "Nikola Tesla"


def test_question_is_trimmed(client: TestClient):
    body = client.post("/ask", json={"question": "   Who discovered oxygen?  \n"}).json()
    assert body["question"] == "Who discovered oxygen?"


def test_unanswerable_question_is_refused_not_guessed(client: TestClient):
    body = client.post("/ask", json={"question": "What is the boiling point of mercury?"}).json()
    assert body["refused"] is True
    assert body["answer"] == REFUSAL_TEXT
    assert body["citations"] == []
    assert not any(p["cited"] for p in body["passages"])


@pytest.mark.parametrize(
    "payload",
    [
        {},  # 缺 question
        {"question": ""},
        {"question": "    "},
        {"question": "ab"},  # 太短
        {"question": "x" * 501},  # 太长
        {"question": "?!?!?!"},  # 没有字母或数字
        {"question": 12345},  # 不是字符串
        {"question": "Who discovered oxygen?", "top_k": 0},
        {"question": "Who discovered oxygen?", "top_k": 11},
        {"question": "Who discovered oxygen?", "top_k": "many"},
        {"question": "Who discovered oxygen?", "mode": "splade"},
        {"question": "Who discovered oxygen?", "rerank": "sometimes"},
        {"question": "Who discovered oxygen?", "topk": 3},  # 字段名拼错
    ],
)
def test_invalid_requests_get_422(client: TestClient, payload: dict):
    assert client.post("/ask", json=payload).status_code == 422


def test_longest_allowed_question_is_accepted(client: TestClient):
    assert client.post("/ask", json={"question": "x" * 500}).status_code == 200


def test_malformed_json_gets_422(client: TestClient):
    response = client.post("/ask", content=b"{not json", headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_ask_requires_post(client: TestClient):
    assert client.get("/ask").status_code == 405


def test_rerank_without_a_reranker_gets_400(client: TestClient):
    response = client.post("/ask", json={"question": "Who discovered oxygen?", "rerank": True})
    assert response.status_code == 400
    assert "reranker" in response.json()["detail"]


def test_rerank_is_applied_when_available(passages: list[Passage], embedder: FakeEmbedder):
    retriever = make_retriever(passages, embedder, FakeReranker(favourite="TARDIS"))
    client = TestClient(create_app(RagPipeline(retriever, ExtractiveGenerator())))
    assert client.get("/health").json()["reranker"] == "fake-reranker"
    body = client.post("/ask", json={"question": "Who discovered oxygen?", "rerank": True, "top_k": 2}).json()
    assert body["reranked"] is True
    assert body["passages"][0]["title"] == "Doctor Who"
    assert body["passages"][0]["scores"]["rerank"] == 1.0


def test_generator_failure_gets_502_with_its_kind(retriever):
    class FailingGenerator:
        name = "claude:test"

        def generate(self, question, passages):
            raise GenerationError("Claude API rate limit reached", kind="rate_limit")

    client = TestClient(create_app(RagPipeline(retriever, FailingGenerator())))
    response = client.post("/ask", json={"question": "Who discovered oxygen?"})
    assert response.status_code == 502
    assert response.json()["detail"] == {"kind": "rate_limit", "message": "Claude API rate limit reached"}


def test_openapi_schema_documents_both_endpoints(client: TestClient):
    paths = client.get("/openapi.json").json()["paths"]
    assert set(paths) == {"/health", "/ask"}
