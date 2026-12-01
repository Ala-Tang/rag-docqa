"""切块：把段落变成检索单位。两种策略：整段，或者带重叠的句子窗口。

块小，命中的内容更聚焦，但一块里的上下文少，答案和它的线索可能被切到两块里；
块大则相反。重叠是为了让落在边界上的内容至少完整出现在某一块里，代价是索引变大。

每个块都记着它来自哪个段落（pid）和在原文里的位置，
所以用小块检索之后，仍然可以回到段落这一级去评测或展示。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ragqa.data import Passage


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    pid: int  # 所属段落
    title: str
    text: str
    start: int  # 在段落原文里的字符区间 [start, end)
    end: int


# 句末标点（后面可以跟引号或括号），然后是空白，再后面是大写字母或数字开头的新句子。
_BOUNDARY = re.compile(r"""([.!?]["'”’)\]]*)(\s+)(?=["'“‘(\[]?[A-Z0-9])""")
# 这些缩写后面的句点不是句子结束。
_ABBREVIATIONS = frozenset(
    "mr mrs ms dr prof st jr sr vs no fig gen col lt sgt capt inc co corp ltd mt u.s e.g i.e".split()
)


def _is_abbreviation(text_before_period: str) -> bool:
    words = text_before_period.split()
    if not words:
        return False
    last = words[-1].lstrip("(\"'“‘[")
    # 单个大写字母多半是人名缩写，比如 "John F. Kennedy"。
    if len(last) == 1 and last.isupper():
        return True
    return last.lower() in _ABBREVIATIONS


def split_sentences(text: str) -> list[tuple[int, int]]:
    """返回每个句子在原文里的 (start, end)。用规则切分，不依赖 NLTK 之类的库。"""
    spans: list[tuple[int, int]] = []
    start = len(text) - len(text.lstrip())
    for match in _BOUNDARY.finditer(text):
        period_at = match.start(1)
        if text[period_at] == "." and _is_abbreviation(text[start:period_at]):
            continue
        spans.append((start, match.end(1)))
        start = match.end(2)
    if text[start:].strip():
        spans.append((start, len(text.rstrip())))
    return spans


def window_ranges(n_sentences: int, window: int, overlap: int) -> list[tuple[int, int]]:
    """n 个句子切成若干个窗口，返回每个窗口的句子下标区间 [first, last)。

    相邻窗口共用 overlap 个句子，也就是每次往前走 window - overlap 句。
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    if not 0 <= overlap < window:
        raise ValueError("overlap must be in [0, window)")
    step = window - overlap
    ranges: list[tuple[int, int]] = []
    first = 0
    while first < n_sentences:
        last = min(first + window, n_sentences)
        ranges.append((first, last))
        if last == n_sentences:
            # 已经覆盖到结尾；再走一步得到的窗口完全包含在这一个里面。
            break
        first += step
    return ranges


def paragraph_chunks(passages: Sequence[Passage]) -> list[Chunk]:
    """一个段落就是一个块。块编号和段落编号相同。"""
    return [
        Chunk(chunk_id=i, pid=p.pid, title=p.title, text=p.text, start=0, end=len(p.text))
        for i, p in enumerate(passages)
    ]


def sentence_window_chunks(passages: Sequence[Passage], window: int = 3, overlap: int = 1) -> list[Chunk]:
    chunks: list[Chunk] = []
    for passage in passages:
        sentences = split_sentences(passage.text)
        for first, last in window_ranges(len(sentences), window, overlap):
            start = sentences[first][0]
            end = sentences[last - 1][1]
            chunks.append(
                Chunk(
                    chunk_id=len(chunks),
                    pid=passage.pid,
                    title=passage.title,
                    text=passage.text[start:end],
                    start=start,
                    end=end,
                )
            )
    return chunks


def make_chunks(
    passages: Sequence[Passage], strategy: str = "paragraph", window: int = 3, overlap: int = 1
) -> list[Chunk]:
    if strategy == "paragraph":
        return paragraph_chunks(passages)
    if strategy == "sentence_window":
        return sentence_window_chunks(passages, window=window, overlap=overlap)
    raise ValueError(f"unknown chunking strategy: {strategy!r}")
