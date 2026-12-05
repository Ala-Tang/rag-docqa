"""答案生成的统一接口，以及不需要大模型的抽取式基线。

接口只有一个方法：给问题和编号好的段落，返回答案、引用的段落编号、是否拒答。
Claude 的实现在 ragqa/llm.py；这里的 ExtractiveGenerator 让整条链路在没有 API key 时也能跑通，
同时给 EM / F1 提供一个“纯规则能做到什么程度”的下限。
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ragqa.chunking import split_sentences
from ragqa.tokenizer import Tokenizer

REFUSAL_TEXT = "I don't know. The retrieved passages do not contain the answer."


@dataclass(frozen=True)
class ContextPassage:
    number: int  # 提示词和引用里用的编号，从 1 开始
    title: str
    text: str


@dataclass(frozen=True)
class Answer:
    text: str
    citations: tuple[int, ...]  # 引用的段落编号；只会包含确实提供过的编号
    refused: bool  # True 表示“资料里没有答案”
    generator: str
    evidence: str = ""  # 抽取式基线给出的原句，方便人工核对


class Generator(Protocol):
    name: str

    def generate(self, question: str, passages: Sequence[ContextPassage]) -> Answer: ...


def refusal(generator: str) -> Answer:
    return Answer(text=REFUSAL_TEXT, citations=(), refused=True, generator=generator)


_EDGE_PUNCTUATION = ".,;:!?\"'()[]“”‘’"
_NUMBER_CUES = ("how many", "how much", "how long", "how old", "how far", "what year", "which year")
_NAME_WORDS = frozenset({"who", "whom", "whose", "where"})
_NUMBER_WORDS = frozenset(
    "january february march april may june july august september october november december "
    "million billion thousand hundred percent".split()
)
_NAME_CONNECTORS = frozenset({"of", "the", "de", "la", "van", "von", "del"})


def answer_type(question: str) -> str:
    """从疑问词猜答案的形态：number（数字或日期）、name（专有名词）、any。"""
    lowered = question.lower()
    words = set(re.findall(r"[a-z]+", lowered))
    if "when" in words or any(cue in lowered for cue in _NUMBER_CUES):
        return "number"
    if words & _NAME_WORDS:
        return "name"
    return "any"


@dataclass(frozen=True)
class _Word:
    index: int  # 是句子里的第几个词
    text: str  # 去掉两端标点之后的词
    start: int
    end: int
    filler: bool  # 停用词，可以出现在答案中间，但不能在两端


def _has_digit(word: _Word) -> bool:
    return any(ch.isdigit() for ch in word.text)


def _is_name(word: _Word) -> bool:
    # 大写开头就当作专有名词。句首的 "The"、"In" 这类词是停用词，在这里被排除；
    # 句首的 "However" 之类会被误判，这是规则方法的已知缺陷。
    return word.text[:1].isupper() and not word.filler


class ExtractiveGenerator:
    """先选句子，再从句子里选片段。

    选句：问题里的词在候选句里越少见，权重越高；句子覆盖的权重占比最高的胜出。
    选片段：去掉句子里和问题重复的词，剩下的连续片段里，挑形态符合疑问词、
    又离问题词最近的那一个。问题里已经有的词不会是答案，这是这个办法唯一的依据。
    """

    def __init__(
        self,
        span: bool = True,
        min_coverage: float = 0.1,
        rank_decay: float = 0.1,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.span = span
        self.min_coverage = min_coverage
        self.rank_decay = rank_decay
        self.tokenizer = tokenizer or Tokenizer()
        self.name = "extractive-span" if span else "extractive-sentence"

    def generate(self, question: str, passages: Sequence[ContextPassage]) -> Answer:
        question_terms = set(self.tokenizer(question))
        candidates: list[tuple[int, ContextPassage, str, set[str]]] = []
        for position, passage in enumerate(passages):
            for start, end in split_sentences(passage.text):
                sentence = passage.text[start:end]
                candidates.append((position, passage, sentence, set(self.tokenizer(sentence))))
        if not question_terms or not candidates:
            return refusal(self.name)

        weights = self._term_weights(question_terms, [terms for _, _, _, terms in candidates])
        total_weight = sum(weights.values())
        best_score, best_coverage, best = -1.0, 0.0, candidates[0]
        for candidate in candidates:
            position, _, _, terms = candidate
            coverage = sum(weights[term] for term in question_terms & terms) / total_weight
            # 检索排在前面的段落更可信：同样的覆盖率，优先用靠前段落里的句子。
            score = coverage / (1.0 + self.rank_decay * position)
            if score > best_score:
                best_score, best_coverage, best = score, coverage, candidate
        # 最好的句子也只覆盖了问题的一小部分，说明这些段落大概率答不了这个问题。
        if best_coverage < self.min_coverage:
            return refusal(self.name)

        _, passage, sentence, _ = best
        text = self._select_span(question, sentence, question_terms) if self.span else sentence
        return Answer(
            text=text, citations=(passage.number,), refused=False, generator=self.name, evidence=sentence
        )

    @staticmethod
    def _term_weights(question_terms: set[str], sentence_terms: list[set[str]]) -> dict[str, float]:
        """和 BM25 的 IDF 同一个公式，只是把“文档”换成这一批候选句子。"""
        n = len(sentence_terms)
        weights: dict[str, float] = {}
        for term in question_terms:
            sf = sum(1 for terms in sentence_terms if term in terms)
            weights[term] = math.log(1.0 + (n - sf + 0.5) / (sf + 0.5))
        return weights

    def _select_span(self, question: str, sentence: str, question_terms: set[str]) -> str:
        runs, question_positions = self._candidate_runs(sentence, question_terms)
        if not runs:
            return sentence
        wanted = answer_type(question)

        def matches_type(run: list[_Word]) -> bool:
            if wanted == "number":
                return any(_has_digit(word) for word in run)
            if wanted == "name":
                return any(_is_name(word) for word in run)
            return True

        def distance(run: list[_Word]) -> int:
            return min(
                (abs(word.index - position) for word in run for position in question_positions), default=0
            )

        # 先看形态对不对，再看离问题词多近，最后取靠前的。
        best = min(runs, key=lambda run: (not matches_type(run), distance(run), run[0].index))
        if matches_type(best):
            best = self._narrow(best, wanted, "year" in question.lower())
        return sentence[best[0].start : best[-1].end]

    def _candidate_runs(self, sentence: str, question_terms: set[str]) -> tuple[list[list[_Word]], list[int]]:
        """把句子切成不含问题词、不跨逗号和括号的连续片段。"""
        runs: list[list[_Word]] = []
        question_positions: list[int] = []
        current: list[_Word] = []

        def flush() -> None:
            # 片段两端的停用词去掉（"the Denver Broncos" -> "Denver Broncos"）。
            while current and current[0].filler:
                current.pop(0)
            while current and current[-1].filler:
                current.pop()
            if current:
                runs.append(list(current))
            current.clear()

        for index, match in enumerate(re.finditer(r"\S+", sentence)):
            raw = match.group()
            core = raw.strip(_EDGE_PUNCTUATION)
            if raw[0] in "([":
                flush()
            terms = self.tokenizer(core)
            if terms and all(term in question_terms for term in terms):
                question_positions.append(index)
                flush()
            elif core:
                start = match.start() + raw.index(core)
                current.append(_Word(index, core, start, start + len(core), filler=not terms))
            # 数字后面的逗号不算分隔："February 7, 2016" 要留在同一个片段里。
            if raw[-1] in ";:)]" or (raw[-1] == "," and not any(ch.isdigit() for ch in core)):
                flush()
        flush()
        return runs, question_positions

    @staticmethod
    def _narrow(run: list[_Word], wanted: str, year_only: bool) -> list[_Word]:
        """在选中的片段里再收窄到数字表达式或专有名词。"""
        if wanted == "number":
            if year_only:
                years = [word for word in run if re.fullmatch(r"\d{4}", word.text)]
                if years:
                    return years[:1]
            keep = [_has_digit(word) or word.text.lower() in _NUMBER_WORDS for word in run]
        elif wanted == "name":
            keep = [_is_name(word) for word in run]
            # 专有名词中间的小写连接词保留："University of Notre Dame"。
            for i in range(1, len(run) - 1):
                if run[i].text.lower() in _NAME_CONNECTORS and keep[i - 1] and _is_name(run[i + 1]):
                    keep[i] = True
        else:
            return run
        if True not in keep:
            return run
        first = keep.index(True)
        last = first
        while last + 1 < len(run) and keep[last + 1]:
            last += 1
        return run[first : last + 1]
