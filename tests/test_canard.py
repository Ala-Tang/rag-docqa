"""CANARD 评测的单元测试。全部离线：手写的几行 CANARD 格式数据、conftest 里的小语料和假模型，不读 parquet、不调用 API。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ragqa.canard_data import build_corpus, group_paragraphs, overlaps, parse_history, rows_to_turns
from ragqa.conversation import ClaudeConversationRewriter, StandaloneQuestion, build_rewrite_prompt
from ragqa.data import Passage
from ragqa.eval_canard import (
    FREE,
    JsonlCache,
    VARIANTS,
    concat_query,
    free_queries,
    haiku_rewrites,
    is_substantial,
    pick_examples,
    record_usage,
    render_markdown,
    retrieve_cached,
    rewrite_quality,
    rouge_l,
    sample_later_turns,
    subsets,
    summarize,
    title_query,
    topic_of,
)

from tests.conftest import FakeEmbedder, make_retriever

TESLA = "Nikola Tesla was an inventor and electrical engineer. Tesla was born in 1856 in Smiljan. He developed the alternating current induction motor."


def _row(turn: int, question: str, rewrite: str, history_tail: list[str], dialog="D1", title="Nikola Tesla",
         context=TESLA, answer="1856"):
    return {
        "History": [title, "Early life"] + history_tail, "QuAC_dialog_id": dialog, "Question": question,
        "Question_no": turn, "Rewrite": rewrite, "true_page_title": title, "true_contexts": context, "answer": answer,
    }


ROWS = [
    _row(1, "Where was he born?", "Where was Nikola Tesla born?", []),
    _row(2, "When?", "When was Nikola Tesla born?", ["Where was he born?", "Smiljan"]),
    _row(3, "What did he develop?", "What did Nikola Tesla develop?",
         ["Where was he born?", "Smiljan", "When?", "CANNOTANSWER"]),
]


def test_parse_history_and_rows():
    title, section, history = parse_history(["T", "S", "q1", "a1", "q2", "CANNOTANSWER"])
    assert (title, section) == ("T", "S")
    assert history == (("q1", "a1"), ("q2", ""))  # 答不出记为空串
    turns = rows_to_turns(ROWS)
    assert [t.turn for t in turns] == [1, 2, 3]
    assert turns[2].history == (("Where was he born?", "Smiljan"), ("When?", ""))
    assert turns[1].qid == "D1#2" and topic_of(turns[1]) == "Nikola Tesla — Early life"


def test_queries_and_substantial():
    turn = rows_to_turns(ROWS)[1]
    q = free_queries(turn)
    assert q["raw"] == "When?" and q["human"] == "When was Nikola Tesla born?"
    assert q["title"] == title_query(turn) == "Nikola Tesla When?"
    assert concat_query(turn) == "Nikola Tesla Early life Where was he born? Smiljan When?"
    assert q["concat_q"] == "Nikola Tesla Early life Where was he born? When?"
    assert q["topic"] == "Nikola Tesla Early life When?"
    assert is_substantial(turn)  # "When?" 和人写的改写差得多
    same = rows_to_turns([_row(2, "Where was Nikola Tesla born?", "Where was Nikola Tesla born?", ["a", "b"])])[0]
    assert not is_substantial(same)


def test_sample_later_turns_is_fixed_and_skips_first_turns():
    turns = rows_to_turns(ROWS * 1)
    picked = sample_later_turns(turns, 5, seed=0)
    assert [t.turn for t in picked] == [2, 3]
    assert picked == sample_later_turns(turns, 5, seed=0)


def test_build_corpus_drops_wiki_copies_of_gold_and_adds_titles():
    turns = rows_to_turns(ROWS)
    wiki = {"Nikola Tesla": TESLA + "\n\nTesla later moved to New York and worked for Edison in 1884.\n\nHe died in 1943."}
    passages, gold, stats = build_corpus(turns, wiki, target_words=12)
    assert gold == {"D1": 0}
    assert passages[0].text.startswith("Nikola Tesla\n") and TESLA in passages[0].text
    distractors = [p.text for p in passages[1:]]
    assert all(TESLA not in text for text in distractors)  # 和标准小节一样的段落被去掉了
    assert any("Edison" in text for text in distractors)
    assert stats["wiki_paragraphs_dropped_as_gold_overlap"] == 1
    assert all(text.startswith("Nikola Tesla\n") for text in distractors)


def test_overlap_and_grouping_helpers():
    assert overlaps("one two three", {("one", "two", "three")})
    assert not overlaps("", {("x",)})
    assert group_paragraphs(["a b", "c d", "e f g h"], target_words=4) == ["a b\n\nc d", "e f g h"]


def test_rouge_l():
    assert rouge_l("when was tesla born", "When was Tesla born?") == 1.0
    assert rouge_l("born tesla", "tesla born") == pytest.approx(0.5)
    assert rouge_l("", "x") == 0.0


def test_rewrite_prompt_with_topic():
    prompt = build_rewrite_prompt([("q", "a")], "f", topic="Tesla — <Early life>")
    assert "<topic>Tesla — &lt;Early life&gt;</topic>" in prompt
    assert prompt.index("<topic>") < prompt.index("<turn")


def test_claude_rewriter_calls_model_on_first_turn_when_topic_given():
    calls = []

    def parse(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(parsed_output=StandaloneQuestion(question="Where was Nikola Tesla born?"),
                               stop_reason="end_turn", usage=SimpleNamespace(input_tokens=5, output_tokens=2))

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(parse=parse)))
    rewriter = ClaudeConversationRewriter(client=client)  # type: ignore[arg-type]
    assert rewriter.rewrite([], "Where was he born?", topic="Nikola Tesla") == "Where was Nikola Tesla born?"
    assert "<topic>Nikola Tesla</topic>" in calls[0]["messages"][0]["content"]
    assert rewriter.rewrite([], "Where was he born?") == "Where was he born?"  # 没有话题、没有历史：不调用
    assert len(calls) == 1


class TopicScripted:
    name = "scripted"

    def __init__(self):
        self.calls = []

    def rewrite(self, history, follow_up, topic=None):
        self.calls.append(topic)
        return f"{follow_up} ({topic})"


def test_haiku_rewrites_are_cached(tmp_path):
    turns = rows_to_turns(ROWS)[1:]
    cache = JsonlCache(tmp_path / "rw.jsonl")
    rewriter = TopicScripted()
    first = haiku_rewrites(turns, rewriter, cache, workers=2)
    assert first["D1#2"] == "When? (Nikola Tesla — Early life)"
    again = haiku_rewrites(turns, rewriter, JsonlCache(tmp_path / "rw.jsonl"))
    assert again == first and len(rewriter.calls) == 2  # 第二次全部命中缓存


def test_record_usage_accumulates(tmp_path):
    path = tmp_path / "usage.json"
    record_usage({"calls": 1, "input_tokens": 1_000_000, "output_tokens": 0}, "claude-haiku-5-5", path)
    total = record_usage({"calls": 2, "input_tokens": 0, "output_tokens": 1_000_000}, "claude-haiku-5-5", path)
    assert total["calls"] == 3 and total["estimated_cost_usd"] == pytest.approx(0.6)


def test_retrieval_summary_and_report_offline(tmp_path):
    turns = rows_to_turns(ROWS)
    corpus = [Passage(0, "Nikola Tesla", TESLA), Passage(1, "Oxygen", "Joseph Priestley discovered oxygen in 1774.")]
    retriever = make_retriever(corpus, FakeEmbedder())
    gold = {"D1": 0}
    free = {t.qid: free_queries(t) for t in turns}
    queries = {name: {q: v[name] for q, v in free.items()} for name in FREE}
    queries["haiku"] = {t.qid: t.rewrite for t in turns}
    pids = {}
    for name in VARIANTS:
        cache = JsonlCache(tmp_path / f"{name}.jsonl")
        pids[name] = retrieve_cached(retriever, turns, queries[name], False, cache, top_k=2)
        assert len(cache.rows) == len(turns)
    row = summarize(turns, pids["human"], gold)
    assert row["recall@1"] == 1.0 and row["questions"] == 3 and row["recall@1_ci95"][1] == 1.0
    assert summarize([], pids["human"], gold) == {"questions": 0}
    parts = subsets(turns)
    assert [len(parts[k]) for k in ("all", "first", "later")] == [3, 1, 2]

    quality = rewrite_quality(turns, {"raw": queries["raw"], "haiku": queries["haiku"]})
    assert quality["haiku"]["exact"] == 1.0 and quality["raw"]["token_f1"] < 1.0
    examples = pick_examples(turns, queries, pids, gold)
    stats = {"gold_sections": 1, "distractor_blocks": 1, "pages": 1, "target_words": 300}
    full = {s: {n: summarize(m, pids[n], gold) for n in FREE} for s, m in parts.items()}
    full["substantial"] = {n: summarize([t for t in turns if is_substantial(t)], pids[n], gold) for n in ("raw",)}
    report = {
        "command": "test",
        "config": {"turns": 3, "dialogs": 1, "sample_size": 2, "rerank_size": 2, "seed": 0, "rewrite_model": "x", "rewrite_effort": "low",
                   "corpus": stats},
        "sample_rerank": None,
        "sample_hybrid": {s: {n: summarize(turns[1:], pids[n], gold) for n in VARIANTS} for s in ("all", "substantial")},
        "full_hybrid": full,
        "rewrite": {"quality": quality, "failures": {},
                    "usage_total": {"calls": 0, "input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0}},
        "examples": examples,
    }
    markdown = render_markdown(report)
    assert "CANARD" in markdown and "(d) 人写的改写（上限）" in markdown and "没有做重排" in markdown
    report["sample_rerank"] = {"all": {n: summarize(turns[1:], pids[n], gold) for n in ("raw", "human")}}
    assert "加重排" in render_markdown(report)


def test_rerank_subset_is_fixed_subset():
    from ragqa.eval_canard import rerank_subset

    turns = rows_to_turns([_row(i, f"q{i}", f"r{i}", ["a", "b"], dialog=f"D{i}") for i in range(2, 12)])
    part = rerank_subset(turns, 4, seed=0)
    assert len(part) == 4 and all(t in turns for t in part)
    assert part == rerank_subset(turns, 4, seed=0)
    assert rerank_subset(turns, 0) == turns
