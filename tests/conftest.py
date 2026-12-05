"""测试共用的小语料和假模型。所有单元测试都不需要 SQuAD 文件和模型文件。"""

from __future__ import annotations

import json
import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from ragqa.chunking import paragraph_chunks
from ragqa.data import Passage
from ragqa.generate import ExtractiveGenerator
from ragqa.pipeline import RagPipeline
from ragqa.retriever import Retriever
from ragqa.store import build_retriever
from ragqa.tokenizer import Tokenizer

TINY_CORPUS = [
    (
        "Super Bowl 50",
        "Super Bowl 50 was an American football game. The Denver Broncos defeated the Carolina "
        "Panthers 24–10 to win the title. The game was played on February 7, 2016, at Levi's Stadium.",
    ),
    (
        "Warsaw",
        "Warsaw is the capital of Poland. The city lies on the Vistula river. "
        "About 1.7 million people live in Warsaw.",
    ),
    (
        "Oxygen",
        "Oxygen is a chemical element with atomic number 8. Joseph Priestley discovered oxygen "
        "in 1774. Plants release oxygen during photosynthesis.",
    ),
    (
        "Nikola Tesla",
        "Nikola Tesla was an inventor and electrical engineer. Tesla was born in 1856 in Smiljan. "
        "He developed the alternating current induction motor.",
    ),
    (
        "Amazon rainforest",
        "The Amazon rainforest covers most of the Amazon basin of South America. "
        "The basin spans 7 million square kilometres. Most of the forest is in Brazil.",
    ),
    (
        "Doctor Who",
        "Doctor Who is a British science fiction television programme. The show first aired in 1963. "
        "The Doctor travels in a time machine called the TARDIS.",
    ),
]


class FakeEmbedder:
    """把每个词哈希到一个固定的维度上，得到词袋向量。结果确定，不需要模型文件。"""

    name = "fake-hashing-embedder"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.queries: list[str] = []
        self._tokenizer = Tokenizer()

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in self._tokenizer(text):
            vector[zlib.crc32(token.encode("utf-8")) % self.dim] += 1.0
        return vector

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._vector(text) for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        self.queries.append(text)
        return self._vector(text)


class FakeReranker:
    """包含 favourite 这个词的候选得高分，其余得 0。用来确认重排确实改变了顺序。"""

    name = "fake-reranker"

    def __init__(self, favourite: str) -> None:
        self.favourite = favourite.lower()
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        return [1.0 if self.favourite in text.lower() else 0.0 for text in texts]


@pytest.fixture
def passages() -> list[Passage]:
    return [Passage(pid=i, title=title, text=text) for i, (title, text) in enumerate(TINY_CORPUS)]


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


def make_retriever(passages: list[Passage], embedder: FakeEmbedder, reranker=None) -> Retriever:
    chunks = paragraph_chunks(passages)
    matrix = embedder.embed_passages([chunk.text for chunk in chunks])
    return build_retriever(chunks, matrix, embedder, reranker)


@pytest.fixture
def retriever(passages: list[Passage], embedder: FakeEmbedder) -> Retriever:
    return make_retriever(passages, embedder)


@pytest.fixture
def pipeline(retriever: Retriever) -> RagPipeline:
    return RagPipeline(retriever, ExtractiveGenerator())


@pytest.fixture
def tiny_squad_path(tmp_path: Path) -> Path:
    """和 SQuAD v1.1 同样结构的小文件：2 篇文章，3 个段落，4 个问题。"""
    payload = {
        "version": "1.1",
        "data": [
            {
                "title": "Super_Bowl_50",
                "paragraphs": [
                    {
                        "context": TINY_CORPUS[0][1],
                        "qas": [
                            {
                                "id": "q1",
                                "question": "Which team won Super Bowl 50? ",
                                "answers": [
                                    {"answer_start": 49, "text": "Denver Broncos"},
                                    {"answer_start": 45, "text": "The Denver Broncos"},
                                ],
                            },
                            {
                                "id": "q2",
                                "question": "When was Super Bowl 50 played?",
                                "answers": [{"answer_start": 0, "text": "February 7, 2016"}],
                            },
                        ],
                    },
                    {
                        "context": TINY_CORPUS[5][1],
                        "qas": [
                            {
                                "id": "q3",
                                "question": "What year did the show first air?",
                                "answers": [{"answer_start": 0, "text": "1963"}],
                            }
                        ],
                    },
                ],
            },
            {
                "title": "Oxygen",
                "paragraphs": [
                    {
                        "context": TINY_CORPUS[2][1],
                        "qas": [
                            {
                                "id": "q4",
                                "question": "Who discovered oxygen?",
                                "answers": [{"answer_start": 0, "text": "Joseph Priestley"}],
                            }
                        ],
                    }
                ],
            },
        ],
    }
    path = tmp_path / "tiny-squad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path
