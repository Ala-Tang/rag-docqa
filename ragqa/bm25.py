"""自己实现的 BM25：倒排索引加逐词累加打分。

对查询里的每个词 t 和文档 d：

    score(t, d) = idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))

    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

tf 是 t 在 d 里出现的次数，df 是包含 t 的文档数，|d| 是文档的词数，avgdl 是平均词数。
k1 控制词频的饱和速度：k1 = 0 时出现一次和出现十次得分相同，k1 越大词频越重要。
b 控制长度归一化的力度：b = 0 完全不管文档长短，b = 1 完全按长度折算。
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from collections.abc import Sequence

from ragqa import config
from ragqa.tokenizer import Tokenizer


class BM25Index:
    def __init__(
        self, tokenizer: Tokenizer | None = None, k1: float = config.BM25_K1, b: float = config.BM25_B
    ) -> None:
        self.tokenizer = tokenizer or Tokenizer()
        # k1 和 b 只在打分时用到，索引里存的是原始词频，所以改参数不用重建索引。
        self.k1 = k1
        self.b = b
        # 倒排表：词 -> [(文档编号, 词频), ...]。查询时只需要看包含查询词的文档。
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.doc_lengths: list[int] = []
        self.avg_doc_length = 0.0

    @classmethod
    def build(
        cls,
        texts: Sequence[str],
        tokenizer: Tokenizer | None = None,
        k1: float = config.BM25_K1,
        b: float = config.BM25_B,
    ) -> "BM25Index":
        index = cls(tokenizer=tokenizer, k1=k1, b=b)
        for doc_id, text in enumerate(texts):
            tokens = index.tokenizer(text)
            index.doc_lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                index.postings.setdefault(term, []).append((doc_id, tf))
        if index.doc_lengths:
            index.avg_doc_length = sum(index.doc_lengths) / len(index.doc_lengths)
        return index

    def __len__(self) -> int:
        return len(self.doc_lengths)

    def idf(self, term: str) -> float:
        """没出现过的词返回 0。

        对数里加 1 是 Lucene 的写法：经典公式在 df 超过一半文档时会变成负数，
        会让“包含查询词”反而扣分。
        """
        df = len(self.postings.get(term, ()))
        if df == 0:
            return 0.0
        n = len(self.doc_lengths)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def _term_score(self, idf: float, tf: int, doc_length: int) -> float:
        length_norm = 1.0 - self.b + self.b * doc_length / self.avg_doc_length
        return idf * tf * (self.k1 + 1.0) / (tf + self.k1 * length_norm)

    def _query_terms(self, query: str) -> list[str]:
        # 查询里重复的词只算一次，顺序保持不变（dict 保序），结果才能复现。
        return list(dict.fromkeys(self.tokenizer(query)))

    def score(self, query: str, doc_id: int) -> float:
        """单个文档的得分。检索不走这里，留着是为了测试和讲解时能逐项核对。"""
        total = 0.0
        for term in self._query_terms(query):
            for posting_doc, tf in self.postings.get(term, ()):
                if posting_doc == doc_id:
                    total += self._term_score(self.idf(term), tf, self.doc_lengths[doc_id])
        return total

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """返回 [(文档编号, 得分)]，按得分从高到低；一个查询词都不包含的文档不会出现。"""
        scores: dict[int, float] = {}
        for term in self._query_terms(query):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for doc_id, tf in postings:
                gain = self._term_score(idf, tf, self.doc_lengths[doc_id])
                scores[doc_id] = scores.get(doc_id, 0.0) + gain
        # 得分相同时按编号从小到大，保证每次运行顺序一致。
        return heapq.nsmallest(top_k, scores.items(), key=lambda item: (-item[1], item[0]))
