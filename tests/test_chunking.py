from __future__ import annotations

import pytest

from ragqa.chunking import (
    make_chunks,
    paragraph_chunks,
    sentence_window_chunks,
    split_sentences,
    window_ranges,
)
from ragqa.data import Passage


def sentences_of(text: str) -> list[str]:
    return [text[start:end] for start, end in split_sentences(text)]


def test_splits_on_sentence_punctuation():
    assert sentences_of("The cat sat. Did it stay? Yes! It did.") == [
        "The cat sat.",
        "Did it stay?",
        "Yes!",
        "It did.",
    ]


def test_abbreviations_do_not_end_a_sentence():
    text = "Dr. Smith met Mr. Jones in the U.S. Army. They talked."
    assert sentences_of(text) == ["Dr. Smith met Mr. Jones in the U.S. Army.", "They talked."]


def test_initials_do_not_end_a_sentence():
    text = "John F. Kennedy was president. He was born in 1917."
    assert sentences_of(text) == ["John F. Kennedy was president.", "He was born in 1917."]


def test_decimal_numbers_are_not_split():
    assert sentences_of("It is 3.5 metres long. It grew.") == ["It is 3.5 metres long.", "It grew."]


def test_closing_quote_stays_with_its_sentence():
    assert sentences_of('He said "Stop." Then he left.') == ['He said "Stop."', "Then he left."]


def test_lowercase_after_period_is_not_a_boundary():
    assert sentences_of("It cost approx. five dollars.") == ["It cost approx. five dollars."]


def test_text_without_final_punctuation_is_one_sentence():
    assert sentences_of("no period here") == ["no period here"]


def test_empty_text_has_no_sentences():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_spans_point_into_the_original_text():
    text = "  First one.   Second one.  "
    spans = split_sentences(text)
    assert spans == [(2, 12), (15, 26)]
    assert [text[start:end] for start, end in spans] == ["First one.", "Second one."]
    # 区间按顺序排列、互不重叠。
    assert all(a_end <= b_start for (_, a_end), (b_start, _) in zip(spans, spans[1:]))


@pytest.mark.parametrize(
    ("n", "window", "overlap", "expected"),
    [
        (5, 3, 1, [(0, 3), (2, 5)]),
        (7, 3, 1, [(0, 3), (2, 5), (4, 7)]),
        (6, 3, 1, [(0, 3), (2, 5), (4, 6)]),
        (5, 2, 0, [(0, 2), (2, 4), (4, 5)]),
        (4, 3, 2, [(0, 3), (1, 4)]),
        (2, 3, 1, [(0, 2)]),  # 句子比窗口少：整段就是一块
        (3, 3, 1, [(0, 3)]),
        (1, 1, 0, [(0, 1)]),
        (0, 3, 1, []),
    ],
)
def test_window_ranges(n: int, window: int, overlap: int, expected: list[tuple[int, int]]):
    assert window_ranges(n, window, overlap) == expected


@pytest.mark.parametrize(("window", "overlap"), [(0, 0), (3, 3), (3, 4), (3, -1)])
def test_window_ranges_rejects_bad_arguments(window: int, overlap: int):
    with pytest.raises(ValueError):
        window_ranges(10, window, overlap)


@pytest.mark.parametrize(("n", "window", "overlap"), [(10, 3, 1), (11, 4, 2), (9, 2, 0), (20, 5, 4)])
def test_windows_cover_every_sentence_and_overlap_as_requested(n: int, window: int, overlap: int):
    ranges = window_ranges(n, window, overlap)
    covered = set()
    for first, last in ranges:
        covered.update(range(first, last))
    assert covered == set(range(n))
    # 除了最后一个可能被截短的窗口，相邻窗口正好共用 overlap 个句子。
    for (_, last_a), (first_b, _) in zip(ranges, ranges[1:]):
        assert last_a - first_b == overlap


def test_paragraph_strategy_keeps_one_chunk_per_passage(passages: list[Passage]):
    chunks = paragraph_chunks(passages)
    assert len(chunks) == len(passages)
    for chunk, passage in zip(chunks, passages):
        assert (chunk.chunk_id, chunk.pid, chunk.text) == (passage.pid, passage.pid, passage.text)
        assert (chunk.start, chunk.end) == (0, len(passage.text))


def test_sentence_window_chunks_point_back_to_their_passage(passages: list[Passage]):
    chunks = sentence_window_chunks(passages, window=2, overlap=1)
    # 每个测试段落有 3 句：窗口 2、重叠 1 时切成 [0, 2) 和 [1, 3) 两块。
    assert len(chunks) == 2 * len(passages)
    assert [chunk.chunk_id for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        parent = passages[chunk.pid]
        assert parent.text[chunk.start : chunk.end] == chunk.text
        assert chunk.title == parent.title


def test_sentence_window_overlap_repeats_the_shared_sentence(passages: list[Passage]):
    first, second = sentence_window_chunks(passages[:1], window=2, overlap=1)
    shared = "The Denver Broncos defeated the Carolina Panthers 24–10 to win the title."
    assert first.text.endswith(shared)
    assert second.text.startswith(shared)


def test_smaller_windows_give_more_and_shorter_chunks(passages: list[Passage]):
    whole = make_chunks(passages, "paragraph")
    windows = make_chunks(passages, "sentence_window", window=1, overlap=0)
    assert len(windows) == 3 * len(whole)
    assert max(len(c.text) for c in windows) < min(len(c.text) for c in whole)


def test_unknown_strategy_is_rejected(passages: list[Passage]):
    with pytest.raises(ValueError):
        make_chunks(passages, "by_token")
