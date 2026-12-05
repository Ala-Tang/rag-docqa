from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ragqa.build_index import build
from ragqa.chunking import paragraph_chunks
from ragqa.data import Passage, load_squad, sample_questions
from ragqa.store import IndexNotReady, fingerprint, load_index, save_index
from tests.conftest import TINY_CORPUS, FakeEmbedder


def test_load_squad_numbers_passages_in_file_order(tiny_squad_path: Path):
    passages, _ = load_squad(tiny_squad_path)
    assert [p.pid for p in passages] == [0, 1, 2]
    assert [p.title for p in passages] == ["Super Bowl 50", "Super Bowl 50", "Oxygen"]  # 下划线换成空格
    assert passages[2].text == TINY_CORPUS[2][1]


def test_load_squad_links_each_question_to_its_paragraph(tiny_squad_path: Path):
    _, questions = load_squad(tiny_squad_path)
    assert [(q.qid, q.gold_pid) for q in questions] == [("q1", 0), ("q2", 0), ("q3", 1), ("q4", 2)]
    assert questions[0].text == "Which team won Super Bowl 50?"  # 首尾空白去掉
    assert questions[0].answers == ("Denver Broncos", "The Denver Broncos")


def test_sample_is_reproducible_and_seed_dependent(tiny_squad_path: Path):
    _, questions = load_squad(tiny_squad_path)
    many = questions * 25  # 100 个
    first = sample_questions(many, 10, seed=0)
    assert first == sample_questions(many, 10, seed=0)
    assert first != sample_questions(many, 10, seed=1)
    assert len(first) == 10


def test_sample_offsets_do_not_overlap():
    from ragqa.data import Question

    questions = [Question(qid=str(i), text=f"q{i}", answers=(), gold_pid=0) for i in range(100)]
    test_part = sample_questions(questions, 40, seed=0, offset=0)
    tune_part = sample_questions(questions, 40, seed=0, offset=40)
    assert not {q.qid for q in test_part} & {q.qid for q in tune_part}
    # 越界时只返回剩下的。
    assert len(sample_questions(questions, 40, seed=0, offset=80)) == 20


def test_sample_size_zero_means_everything(tiny_squad_path: Path):
    _, questions = load_squad(tiny_squad_path)
    assert sample_questions(questions, 0) == questions


def test_fingerprint_depends_on_text_and_boundaries():
    assert fingerprint(["ab", "c"]) == fingerprint(["ab", "c"])
    assert fingerprint(["ab", "c"]) != fingerprint(["a", "bc"])
    assert fingerprint(["ab", "c"]) != fingerprint(["ab", "d"])


def test_index_round_trip(tmp_path: Path, passages: list[Passage], embedder: FakeEmbedder):
    chunks = paragraph_chunks(passages)
    matrix = embedder.embed_passages([c.text for c in chunks])
    save_index(tmp_path / "idx", chunks, matrix, {"embedder": embedder.name, "chunking": "paragraph"})
    loaded_chunks, loaded_matrix, meta = load_index(tmp_path / "idx")
    assert loaded_chunks == chunks
    assert np.array_equal(loaded_matrix, matrix)
    assert meta["embedder"] == "fake-hashing-embedder"
    assert (meta["chunks"], meta["dim"]) == (6, 256)


def test_missing_index_gives_a_helpful_error(tmp_path: Path):
    with pytest.raises(IndexNotReady, match="build_index"):
        load_index(tmp_path / "nothing-here")


def test_edited_chunk_text_is_detected(tmp_path: Path, passages: list[Passage], embedder: FakeEmbedder):
    chunks = paragraph_chunks(passages)
    save_index(tmp_path, chunks, embedder.embed_passages([c.text for c in chunks]), {})
    lines = (tmp_path / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["text"] = "this text no longer matches the cached vector"
    lines[0] = json.dumps(first)
    (tmp_path / "chunks.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(IndexNotReady, match="do not match"):
        load_index(tmp_path)


def test_row_count_mismatch_is_detected(tmp_path: Path, passages: list[Passage], embedder: FakeEmbedder):
    chunks = paragraph_chunks(passages)
    save_index(tmp_path, chunks, embedder.embed_passages([c.text for c in chunks]), {})
    np.save(tmp_path / "embeddings.npy", np.zeros((2, 256), dtype=np.float32))
    with pytest.raises(IndexNotReady, match="embedding rows"):
        load_index(tmp_path)


def test_build_writes_a_loadable_index(tmp_path: Path, tiny_squad_path: Path, embedder: FakeEmbedder):
    summary = build(tiny_squad_path, tmp_path / "idx", embedder)
    assert (summary["passages"], summary["chunks"], summary["dim"]) == (3, 3, 256)
    chunks, matrix, meta = load_index(tmp_path / "idx")
    assert [c.pid for c in chunks] == [0, 1, 2]
    assert matrix.shape == (3, 256)
    assert meta["chunking"] == "paragraph"


def test_build_with_sentence_windows(tmp_path: Path, tiny_squad_path: Path, embedder: FakeEmbedder):
    summary = build(tiny_squad_path, tmp_path / "idx", embedder, chunking="sentence_window", window=2, overlap=1)
    assert summary["chunks"] == 6  # 3 个段落，每段 3 句，各切成 2 块
    _, _, meta = load_index(tmp_path / "idx")
    assert (meta["window"], meta["overlap"]) == (2, 1)
