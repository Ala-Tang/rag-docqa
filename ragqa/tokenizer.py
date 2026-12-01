"""BM25 用的分词器：小写、去重音、按字母数字切词、去停用词、去复数词尾。

文件没有叫 tokenize.py，是因为标准库里有同名模块；
直接运行包里的脚本时，同名文件会把标准库的那个挡住。

只处理英文。中文没有空格分词，要换成专门的分词器（比如 jieba），这里没有做。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_WORD = re.compile(r"[a-z0-9]+")

# 只列最常见的虚词。BM25 的 IDF 本来就会压低高频词的权重，
# 去掉它们主要是为了让倒排表更短、查询更快，对排序影响不大。
# "s" 和 "t" 是 "Newton's"、"don't" 按标点切开后剩下的碎片。
STOPWORDS = frozenset(
    """
    a an and are as at be been but by did do does for from had has have how in into is it its
    of on or s t than that the their there these they this to was were what when where which
    who whom whose why will with would
    """.split()
)


def fold(text: str) -> str:
    """小写并去掉重音符号：'Kraków' -> 'krakow'。提问的人常常不打重音。"""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower()


def stem_plural(token: str) -> str:
    """只处理复数词尾的轻量词干化，思路来自 Harman 1991 的 S-stemmer。

    目的是让 "countries" 和 "country"、"teams" 和 "team"、"churches" 和 "church" 能对上。
    规则很保守：宁可漏掉一些变形（比如 "movies" 会变成 "movy"，和 "movie" 对不上），
    也不像 Porter 词干化那样把 "university" 和 "universe" 并到一起。
    """
    if len(token) <= 3:
        return token
    if token.endswith(("sses", "xes", "ches", "shes")):
        return token[:-2]
    if token.endswith("ies") and not token.endswith(("eies", "aies")):
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith(("us", "ss", "is")):
        return token[:-1]
    return token


@dataclass(frozen=True)
class Tokenizer:
    """建索引和处理查询必须用同一个分词器，所以把选项固定在一个对象里。"""

    remove_stopwords: bool = True
    stem: bool = True

    def __call__(self, text: str) -> list[str]:
        tokens = _WORD.findall(fold(text))
        if self.remove_stopwords:
            tokens = [token for token in tokens if token not in STOPWORDS]
        if self.stem:
            tokens = [stem_plural(token) for token in tokens]
        return tokens
