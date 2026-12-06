"""从 SQuAD dev 造一个“合成的”多轮对话检索评测集。

    uv run --env-file .env python -m ragqa.build_conversations --size 150 --seed 0

做法：
1. 挑出至少有 3 个问题的段落，固定种子随机取 size 个；
2. 每个段落取文件里的前 3 个问题：第 1 个原样作为第一轮（本来就是独立问题），
   第 2、3 个交给 Claude Haiku，改写成“接着上一轮往下问”的口语追问（用代词、省略指代前文）；
3. 原来的 SQuAD 问题留作标准改写（gold rewrite），这个段落就是标准段落；
4. 质量检查：生成的追问如果和原问题一样，或者还原样包含段落标题、上一轮答案、
   和前面轮次共有的专有名词，说明它其实不依赖上下文，标记为不参与评测，并统计个数。

这是合成数据，不是真人对话：追问是模型按指令写的，标准改写是 SQuAD 原题。
弱点写在 docs/notes/conversation.md 里。输出在 data/conversations/（被 .gitignore 忽略）。
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import re
import sys
import threading
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import anthropic
from pydantic import BaseModel, Field, ValidationError

from ragqa import config
from ragqa.conversation import (
    DEFAULT_REWRITE_EFFORT,
    DEFAULT_REWRITE_MODEL,
    REQUEST_TIMEOUT_SECONDS,
    REWRITE_MAX_TOKENS,
    RewriteError,
    estimate_cost_usd,
)
from ragqa.data import Passage, Question, load_squad

DEFAULT_OUT = config.DATA_DIR / "conversations" / "squad_conv.jsonl"
TURNS_PER_CONVERSATION = 3

WRITER_SYSTEM_PROMPT = """\
You help build a test set for conversational search. You get the first turn of a \
conversation (a question and its answer) and a list of later questions about the same \
document. Each later question is currently written as a standalone question.

Rewrite each later question into the way a person would naturally ask it as the next turn \
of this conversation, after the earlier turns:
- Replace things that were already mentioned in earlier turns (the topic of the conversation, \
the document title, names and answers from earlier turns) with pronouns such as "it", "he", \
"they", "that", "there", or leave them out where a person would.
- Do not change what is being asked. Given the earlier turns, the rewritten question must have \
exactly the same meaning and the same answer as the original.
- Keep new information that only appears in that question (it is needed to find the answer).
- Do not answer the questions.
- Return the rewritten questions in the same order, one for each input question.
"""


class FollowUps(BaseModel):
    follow_ups: list[str] = Field(description="One rewritten follow-up per input question, same order.")


class FollowUpWriter(Protocol):
    name: str

    def write(self, title: str, first_question: str, first_answer: str, originals: Sequence[str]) -> list[str]:
        """把 originals 里的独立问题改成依赖前文的追问，长度和顺序不变。"""
        ...


def build_writer_prompt(title: str, first_question: str, first_answer: str, originals: Sequence[str]) -> str:
    items = "\n".join(
        f'<question number="{i}">{html.escape(text, quote=False)}</question>'
        for i, text in enumerate(originals, start=1)
    )
    return (
        f"<document_title>{html.escape(title, quote=False)}</document_title>\n"
        f"<first_turn>\n<user>{html.escape(first_question, quote=False)}</user>\n"
        f"<assistant>{html.escape(first_answer, quote=False)}</assistant>\n</first_turn>\n"
        f"<later_questions>\n{items}\n</later_questions>"
    )


class ClaudeFollowUpWriter:
    """一次调用改写一个对话里的全部追问，这样同一个对话里的几句话能前后连贯。"""

    def __init__(self, model: str = DEFAULT_REWRITE_MODEL, effort: str = DEFAULT_REWRITE_EFFORT,
                 client: anthropic.Anthropic | None = None) -> None:
        self.model = model
        self.effort = effort
        self._client = client or anthropic.Anthropic(timeout=REQUEST_TIMEOUT_SECONDS)
        self.name = f"claude-followups:{model}"
        self.usage: dict[str, int] = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        self._lock = threading.Lock()

    def write(self, title: str, first_question: str, first_answer: str, originals: Sequence[str]) -> list[str]:
        try:
            response: Any = self._client.beta.messages.parse(
                model=self.model,
                max_tokens=REWRITE_MAX_TOKENS,
                system=WRITER_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_writer_prompt(title, first_question, first_answer, originals)}],
                output_format=FollowUps,
                output_config={"effort": self.effort},
            )
        except anthropic.APIStatusError as exc:
            raise RewriteError(f"Claude API error {exc.status_code}: {exc.message}", kind="api") from exc
        except anthropic.APIConnectionError as exc:
            raise RewriteError("could not reach the Claude API", kind="connection") from exc
        except ValidationError as exc:
            raise RewriteError(f"model output did not match FollowUps: {exc}", kind="invalid_output") from exc
        usage = getattr(response, "usage", None)
        with self._lock:
            self.usage["calls"] += 1
            self.usage["input_tokens"] += getattr(usage, "input_tokens", 0) or 0
            self.usage["output_tokens"] += getattr(usage, "output_tokens", 0) or 0
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise RewriteError(f"unusable response (stop_reason={response.stop_reason})", kind="invalid_output")
        follow_ups = [text.strip() for text in response.parsed_output.follow_ups]
        if len(follow_ups) != len(originals):
            raise RewriteError(f"expected {len(originals)} follow-ups, got {len(follow_ups)}", kind="invalid_output")
        return follow_ups


def select_paragraphs(
    questions: Sequence[Question], size: int, seed: int = 0, min_questions: int = TURNS_PER_CONVERSATION
) -> list[tuple[int, list[Question]]]:
    """按段落分组（保持文件里的顺序），挑至少有 min_questions 个问题的段落，固定种子抽 size 个。"""
    grouped: dict[int, list[Question]] = {}
    for question in questions:
        grouped.setdefault(question.gold_pid, []).append(question)
    eligible = sorted(pid for pid, qs in grouped.items() if len(qs) >= min_questions)
    picked = random.Random(seed).sample(eligible, min(size, len(eligible)))
    return [(pid, grouped[pid][:min_questions]) for pid in picked]


# 大写词后面可以跟大写词或数字（"Super Bowl 50"），中间允许 of / the 之类的连接词。
_CAPITALISED = re.compile(r"[A-Z][\w'’.\-]*(?:\s+(?:(?:of|the|de|and)\s+)?(?:[A-Z][\w'’.\-]*|\d+))*")
_QUESTION_WORDS = frozenset("What Which Who Whom Whose When Where Why How In On At By For To The A An Is Are Was Were Did Do Does".split())


def capitalised_spans(text: str) -> set[str]:
    """问题里大写开头的连续词组，当作专有名词的粗略近似。句首的疑问词不算。"""
    spans = set()
    for match in _CAPITALISED.finditer(text):
        words = match.group().split()
        while words and words[0] in _QUESTION_WORDS:
            words.pop(0)
        span = " ".join(words).strip(".’'")
        if len(span) >= 2:
            spans.add(span)
    return spans


def key_entities(title: str, earlier_questions: Sequence[str], earlier_answers: Sequence[str], original: str) -> list[str]:
    """前文已经出现过、追问里理应用代词或省略替换掉的词：段落标题、前面轮次的答案、
    原问题和前面轮次共有的专有名词。"""
    entities = {title}
    entities.update(answer for answer in earlier_answers if len(answer) >= 2)
    earlier_text = " ".join(earlier_questions)
    entities.update(span for span in capitalised_spans(original) if span in earlier_text)
    return sorted(entity for entity in entities if entity.strip())


def _contains(text: str, phrase: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(phrase.lower()) + r"(?!\w)", text.lower()) is not None


def check_follow_up(original: str, generated: str, entities: Sequence[str]) -> str | None:
    """返回丢弃原因；None 表示通过。只检查“是不是真的依赖上下文”，不检查语义是否等价。"""
    if not generated.strip():
        return "empty"
    if generated.strip().lower() == original.strip().lower():
        return "unchanged"
    for entity in entities:
        if _contains(generated, entity):
            return "contains_entity"
    return None


def build_conversation(conv_id: str, passage: Passage, questions: Sequence[Question], writer: FollowUpWriter) -> dict:
    first, later = questions[0], list(questions[1:])
    first_answer = first.answers[0] if first.answers else ""
    generated = writer.write(passage.title, first.text, first_answer, [q.text for q in later])
    turns = [{
        "qid": first.qid, "question": first.text, "gold_rewrite": first.text, "answers": list(first.answers),
        "gold_pid": first.gold_pid, "follow_up": False, "kept": False, "drop_reason": "first_turn",
    }]
    for question, text in zip(later, generated):
        turns.append({
            "qid": question.qid, "question": text, "gold_rewrite": question.text, "answers": list(question.answers),
            "gold_pid": question.gold_pid, "follow_up": True, "kept": False, "drop_reason": None,
        })
    conversation = {"conv_id": conv_id, "pid": passage.pid, "title": passage.title, "synthetic": True, "turns": turns}
    return apply_quality_check(conversation)


def apply_quality_check(conversation: dict) -> dict:
    """按存下来的字段重新判断每个追问保留还是丢弃。不调用模型，可以对已有文件重跑。"""
    earlier_questions: list[str] = []
    earlier_answers: list[str] = []
    for turn in conversation["turns"]:
        if turn["follow_up"]:
            entities = key_entities(conversation["title"], earlier_questions, earlier_answers, turn["gold_rewrite"])
            reason = check_follow_up(turn["gold_rewrite"], turn["question"], entities)
            turn["kept"], turn["drop_reason"] = reason is None, reason
        earlier_questions.append(turn["gold_rewrite"])
        earlier_answers.append(turn["answers"][0] if turn["answers"] else "")
    return conversation


def load_conversations(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def drop_stats(conversations: Sequence[dict]) -> dict:
    follow_ups = [t for c in conversations for t in c["turns"] if t["follow_up"]]
    return {
        "conversations": len(conversations),
        "follow_ups_generated": len(follow_ups),
        "follow_ups_kept": sum(t["kept"] for t in follow_ups),
        "dropped": dict(Counter(t["drop_reason"] for t in follow_ups if not t["kept"])),
    }


def write_conversations(path: Path, conversations: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for conversation in conversations:
            handle.write(json.dumps(conversation, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a synthetic conversational retrieval set from SQuAD dev.")
    parser.add_argument("--size", type=int, default=150, help="number of conversations (paragraphs)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--recheck", action="store_true",
                        help="re-apply the quality check to an existing --out file, without calling the API")
    args = parser.parse_args()
    stats_path = args.out.with_suffix(".stats.json")

    if args.recheck:
        conversations = [apply_quality_check(c) for c in load_conversations(args.out)]
        write_conversations(args.out, conversations)
        stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
        stats.update(drop_stats(conversations))
        stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return

    passages, questions = load_squad(config.SQUAD_PATH)
    selected = select_paragraphs(questions, args.size, seed=args.seed)
    writer = ClaudeFollowUpWriter(model=os.environ.get("RAGQA_REWRITE_MODEL", DEFAULT_REWRITE_MODEL))
    failures: Counter[str] = Counter()
    lock = threading.Lock()

    def one(item: tuple[int, tuple[int, list[Question]]]) -> dict | None:
        index, (pid, qs) = item
        try:
            return build_conversation(f"c{index:04d}", passages[pid], qs, writer)
        except RewriteError as exc:
            with lock:
                failures[exc.kind] += 1
            print(f"c{index:04d} failed: {exc}", file=sys.stderr)
            return None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        conversations = [c for c in pool.map(one, enumerate(selected)) if c is not None]
    write_conversations(args.out, conversations)

    stats = {
        **drop_stats(conversations), "failed_conversations": dict(failures),
        "seed": args.seed, "model": writer.model, "effort": writer.effort, "usage": writer.usage,
        "estimated_cost_usd": estimate_cost_usd(writer.usage, writer.model),
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
