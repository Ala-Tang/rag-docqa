from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ragqa.download import download_squad, folder_bytes, sha256_of
from ragqa.generate import ExtractiveGenerator
from ragqa.pipeline import RagPipeline, make_generator, to_context
from ragqa.retriever import Retriever


def test_to_context_numbers_passages_from_one_in_rank_order(retriever: Retriever):
    hits = retriever.retrieve("Who discovered oxygen?", top_k=3)
    context = to_context(hits)
    assert [passage.number for passage in context] == [1, 2, 3]
    assert [passage.text for passage in context] == [hit.chunk.text for hit in hits]
    assert context[0].title == "Oxygen"


def test_pipeline_returns_answer_hits_and_timing(pipeline: RagPipeline):
    result = pipeline.ask("How many people live in Warsaw?", top_k=2, mode="hybrid")
    assert result.question == "How many people live in Warsaw?"
    assert result.answer.text == "1.7 million"
    assert len(result.hits) == 2
    assert result.hits[result.answer.citations[0] - 1].chunk.title == "Warsaw"
    timing = result.timing_ms
    assert set(timing) == {"retrieve", "generate", "total"}
    assert timing["total"] == pytest.approx(timing["retrieve"] + timing["generate"])


def test_pipeline_with_nothing_retrieved_refuses(pipeline: RagPipeline):
    # BM25 对没有可索引词的问题返回空列表，生成器拿到空上下文应该拒答。
    result = pipeline.ask("???", mode="bm25")
    assert result.hits == []
    assert result.answer.refused


def test_make_generator():
    assert isinstance(make_generator("extractive"), ExtractiveGenerator)
    with pytest.raises(ValueError, match="unknown generator"):
        make_generator("gpt")


def test_make_generator_builds_the_claude_generator_without_calling_it(monkeypatch: pytest.MonkeyPatch):
    # 构造客户端不会访问网络；真正发请求是在 generate() 里，这里不调用。
    monkeypatch.delenv("RAGQA_MODEL", raising=False)
    generator = make_generator("claude")
    assert generator.name == "claude:claude-opus-5-5"


def test_download_validates_and_writes_the_file(tmp_path: Path, tiny_squad_path: Path):
    dest = tmp_path / "data" / "dev.json"
    result = download_squad(url=tiny_squad_path.as_uri(), dest=dest)
    assert result == dest
    assert json.loads(dest.read_text(encoding="utf-8"))["version"] == "1.1"
    assert not dest.with_suffix(".part").exists()


def test_download_is_skipped_when_the_file_exists(tmp_path: Path, tiny_squad_path: Path):
    dest = tmp_path / "dev.json"
    dest.write_text("already here", encoding="utf-8")
    download_squad(url=tiny_squad_path.as_uri(), dest=dest)
    assert dest.read_text(encoding="utf-8") == "already here"
    download_squad(url=tiny_squad_path.as_uri(), dest=dest, force=True)
    assert dest.read_text(encoding="utf-8") != "already here"


def test_download_rejects_a_file_that_is_not_squad(tmp_path: Path):
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"version": "2.0", "data": []}), encoding="utf-8")
    dest = tmp_path / "dev.json"
    with pytest.raises(ValueError, match="not SQuAD v1.1"):
        download_squad(url=wrong.as_uri(), dest=dest)
    # 校验失败时不留下半成品文件。
    assert not dest.exists()
    assert not dest.with_suffix(".part").exists()


def test_sha256_and_folder_size(tmp_path: Path):
    (tmp_path / "a.bin").write_bytes(b"abc")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"12345")
    assert sha256_of(tmp_path / "a.bin") == hashlib.sha256(b"abc").hexdigest()
    assert folder_bytes(tmp_path) == 8
