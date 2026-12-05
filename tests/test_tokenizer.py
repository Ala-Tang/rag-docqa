from __future__ import annotations

import pytest

from ragqa.tokenizer import STOPWORDS, Tokenizer, fold, stem_plural

RAW = Tokenizer(remove_stopwords=False, stem=False)


def test_lowercases_and_splits_on_punctuation():
    assert RAW("Hello, World! It's 2016.") == ["hello", "world", "it", "s", "2016"]


def test_hyphens_and_commas_split_tokens():
    assert RAW("well-known 1,000") == ["well", "known", "1", "000"]


def test_fold_removes_accents():
    assert fold("Kraków Café") == "krakow cafe"


def test_accented_and_plain_spelling_give_the_same_token():
    assert Tokenizer()("Kraków") == Tokenizer()("Krakow") == ["krakow"]


def test_stopwords_are_removed_by_default():
    assert Tokenizer(stem=False)("What is the capital of Poland?") == ["capital", "poland"]


def test_stopwords_can_be_kept():
    assert RAW("What is the capital?") == ["what", "is", "the", "capital"]


def test_possessive_fragment_is_a_stopword():
    # "Newton's" 切开后剩下的 "s" 不应该进索引。
    assert Tokenizer()("Newton's laws") == ["newton", "law"]
    assert {"s", "t"} <= STOPWORDS


@pytest.mark.parametrize(
    ("word", "stem"),
    [
        ("teams", "team"),
        ("countries", "country"),
        ("cities", "city"),
        ("churches", "church"),
        ("boxes", "box"),
        ("classes", "class"),
        ("class", "class"),  # ss 结尾不动
        ("bus", "bus"),  # 三个字母以内不动
        ("status", "status"),  # us 结尾不动
        ("analysis", "analysis"),  # is 结尾不动
        ("houses", "house"),
        ("team", "team"),
    ],
)
def test_stem_plural(word: str, stem: str):
    assert stem_plural(word) == stem


def test_singular_and_plural_match_after_tokenizing():
    tokenizer = Tokenizer()
    assert tokenizer("countries") == tokenizer("country")
    assert tokenizer("Which teams?") == tokenizer("team")


def test_stemming_can_be_disabled():
    assert Tokenizer(stem=False)("teams") == ["teams"]


def test_empty_and_symbol_only_text_give_no_tokens():
    assert Tokenizer()("") == []
    assert Tokenizer()("?!... --") == []


def test_tokenizers_with_same_options_are_equal():
    # 建索引和查询各自构造一个分词器时，选项相同就应该被视为同一个。
    assert Tokenizer() == Tokenizer(remove_stopwords=True, stem=True)
    assert Tokenizer() != Tokenizer(stem=False)
