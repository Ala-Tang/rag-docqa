"""读取 SQuAD v1.1，整理成“段落”和“问题”两张表。

检索的单位是段落。每个问题是标注者看着某一个段落写出来的，
所以这个段落就是它的标准答案（gold），不需要另外标注相关性。
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    pid: int  # 段落在语料里的下标，也是评测时比对的 id
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    qid: str
    text: str
    answers: tuple[str, ...]  # 多位标注者给的答案，算 EM / F1 时取最好的一个
    gold_pid: int


def load_squad(path: Path) -> tuple[list[Passage], list[Question]]:
    """按文件里的顺序给段落编号，问题记下它所属段落的编号。"""
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    passages: list[Passage] = []
    questions: list[Question] = []
    for article in payload["data"]:
        # 标题在文件里是 "Super_Bowl_50" 这种形式。
        title = article["title"].replace("_", " ")
        for paragraph in article["paragraphs"]:
            pid = len(passages)
            passages.append(Passage(pid=pid, title=title, text=paragraph["context"]))
            for qa in paragraph["qas"]:
                answers = tuple(answer["text"] for answer in qa["answers"])
                questions.append(
                    Question(qid=qa["id"], text=qa["question"].strip(), answers=answers, gold_pid=pid)
                )
    return passages, questions


def sample_questions(
    questions: list[Question], size: int, seed: int = 0, offset: int = 0
) -> list[Question]:
    """固定种子打乱后取 [offset, offset + size) 这一段；size <= 0 表示全部。

    同一个种子下，不同 offset 取到的问题互不重叠。
    这样可以拿一段来试参数，另一段只用来报最终数字，避免在评测集上调参。
    """
    if size <= 0:
        return list(questions)
    order = list(range(len(questions)))
    random.Random(seed).shuffle(order)
    picked = order[offset : offset + size]
    return [questions[i] for i in picked]


def main() -> None:
    """打印语料的基本统计：uv run python -m ragqa.data"""
    from ragqa import config

    passages, questions = load_squad(config.SQUAD_PATH)
    words = sorted(len(passage.text.split()) for passage in passages)
    print(f"articles   {len({passage.title for passage in passages})}")
    print(f"passages   {len(passages)}")
    print(f"questions  {len(questions)}")
    print(
        f"words per passage  min {words[0]}  median {words[len(words) // 2]}  "
        f"mean {sum(words) / len(words):.1f}  max {words[-1]}"
    )
    question_words = [len(question.text.split()) for question in questions]
    print(f"words per question mean {sum(question_words) / len(question_words):.1f}")


if __name__ == "__main__":
    main()
