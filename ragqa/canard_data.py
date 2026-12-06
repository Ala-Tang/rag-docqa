"""读取 CANARD（真人写的对话问题改写），并搭一个检索语料。

CANARD（Elgohary 等，2019）在 QuAC 对话上请人把依赖上下文的问题改写成独立问题。
这里用的是带维基百科原文的测试集 data/canard/canard_wiki_test.parquet（5,571 轮，771 段对话）：
    History        [页面标题, 小节标题, 问1, 答1, 问2, 答2, ...]
    Question       这一轮的原话（依赖上下文）
    Rewrite        人写的独立问题
    true_contexts  这段对话所依据的维基百科小节（QuAC 的原文）
    true_contexts_wiki  整个维基百科页面（版本和 QuAC 的小节不完全一致）

语料怎么搭（理由写在 docs/notes/conversation.md）：
- 771 个标准小节，每个是一个检索单位，这一轮的标准答案就是它所在对话的小节；
- 干扰项：同一批 608 个维基页面里的其他内容，按空行切段、再合并到约 300 词一块；
  和任一标准小节重合的段落（按 8 词片段判断）先去掉，免得同一段内容出现两次、把对的判成错的；
- 每块前面都加页面标题，标准小节和干扰项一视同仁。
这样每个问题都要在“同一页面的其他小节”这种难的干扰项里挑出对的那一节，不是只认出页面就够。

读 parquet 需要 pyarrow，项目没有把它列为依赖：用 `uv run --with pyarrow ...` 运行。
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ragqa import config
from ragqa.conversation import Turn
from ragqa.data import Passage

CANARD_PATH = config.DATA_DIR / "canard" / "canard_wiki_test.parquet"
NO_ANSWER = "CANNOTANSWER"
SHINGLE = 8  # 判断“段落和标准小节重合”用的词片段长度
OVERLAP_DROP = 0.3  # 段落里有这么多比例的 8 词片段出现在标准小节里，就算重合、不当干扰项
TARGET_WORDS = 300  # 干扰块的目标长度，和标准小节（中位数约 380 词）差不多


@dataclass(frozen=True)
class CanardTurn:
    dialog_id: str
    turn: int  # Question_no，从 1 开始
    question: str  # 原话
    rewrite: str  # 人写的独立问题
    title: str  # 维基页面标题
    section: str  # 小节标题
    history: tuple[Turn, ...]  # 之前各轮的 (问题, 答案)；答不出的答案记为空串
    answer: str
    context: str  # 标准小节原文

    @property
    def qid(self) -> str:
        return f"{self.dialog_id}#{self.turn}"


def parse_history(history: Sequence[str]) -> tuple[str, str, tuple[Turn, ...]]:
    """History 的前两项是页面标题和小节标题，后面问答交替。"""
    title = history[0] if history else ""
    section = history[1] if len(history) > 1 else ""
    rest = list(history[2:])
    turns = []
    for i in range(0, len(rest) - 1, 2):
        answer = rest[i + 1]
        turns.append((rest[i], "" if answer == NO_ANSWER else answer))
    return title, section, tuple(turns)


def rows_to_turns(rows: Iterable[Mapping]) -> list[CanardTurn]:
    turns = []
    for row in rows:
        title, section, history = parse_history(list(row["History"]))
        turns.append(CanardTurn(
            dialog_id=row["QuAC_dialog_id"], turn=int(row["Question_no"]), question=row["Question"].strip(),
            rewrite=row["Rewrite"].strip(), title=row.get("true_page_title") or title, section=section,
            history=history, answer=row["answer"], context=row["true_contexts"],
        ))
    return turns


def read_rows(path: Path = CANARD_PATH) -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - 取决于运行环境
        raise SystemExit("reading CANARD needs pyarrow: run with `uv run --with pyarrow ...`") from exc
    columns = ["History", "QuAC_dialog_id", "Question", "Question_no", "Rewrite",
               "true_page_title", "true_contexts", "answer", "true_contexts_wiki"]
    return pq.read_table(path, columns=columns).to_pylist()


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _shingles(words: Sequence[str], n: int = SHINGLE) -> set[tuple[str, ...]]:
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def overlaps(paragraph: str, gold_shingles: set[tuple[str, ...]]) -> bool:
    """段落的 8 词片段里有 OVERLAP_DROP 以上出现在标准小节里，就认为是同一段内容。"""
    shingles = _shingles(_words(paragraph))
    if not shingles:
        return False
    return len(shingles & gold_shingles) / len(shingles) >= OVERLAP_DROP


def group_paragraphs(paragraphs: Sequence[str], target_words: int = TARGET_WORDS) -> list[str]:
    """把相邻的段落合并到大约 target_words 词一块，不拆开段落。"""
    blocks, current, count = [], [], 0
    for paragraph in paragraphs:
        n = len(paragraph.split())
        if current and count + n > target_words:
            blocks.append("\n\n".join(current))
            current, count = [], 0
        current.append(paragraph)
        count += n
    if current:
        blocks.append("\n\n".join(current))
    return blocks


def build_corpus(
    turns: Sequence[CanardTurn], wiki_pages: Mapping[str, str], target_words: int = TARGET_WORDS
) -> tuple[list[Passage], dict[str, int], dict]:
    """返回 (段落列表, 对话 id -> 标准小节的 pid, 统计)。标准小节排在最前面。

    每块的文本是 "页面标题\\n正文"：检索器只看文本，标题要放进去才能被用到。
    """
    passages: list[Passage] = []
    gold_by_dialog: dict[str, int] = {}
    gold_text_by_page: dict[str, list[str]] = {}
    for turn in turns:
        if turn.dialog_id in gold_by_dialog:
            continue
        gold_by_dialog[turn.dialog_id] = len(passages)
        passages.append(Passage(pid=len(passages), title=turn.title, text=f"{turn.title}\n{turn.context}"))
        gold_text_by_page.setdefault(turn.title, []).append(turn.context)

    dropped = kept = 0
    for title in sorted(wiki_pages):
        gold_shingles: set[tuple[str, ...]] = set()
        for text in gold_text_by_page.get(title, []):
            gold_shingles |= _shingles(_words(text))
        paragraphs = []
        for paragraph in re.split(r"\n\s*\n", wiki_pages[title]):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            if overlaps(paragraph, gold_shingles):
                dropped += 1
                continue
            kept += 1
            paragraphs.append(paragraph)
        for block in group_paragraphs(paragraphs, target_words):
            passages.append(Passage(pid=len(passages), title=title, text=f"{title}\n{block}"))
    stats = {
        "gold_sections": len(gold_by_dialog),
        "pages": len(wiki_pages),
        "distractor_blocks": len(passages) - len(gold_by_dialog),
        "wiki_paragraphs_kept": kept,
        "wiki_paragraphs_dropped_as_gold_overlap": dropped,
        "target_words": target_words,
    }
    return passages, gold_by_dialog, stats


def load_canard(path: Path = CANARD_PATH) -> tuple[list[CanardTurn], dict[str, str]]:
    """返回所有轮次，以及 页面标题 -> 维基全文。"""
    rows = read_rows(path)
    pages = {row["true_page_title"]: row["true_contexts_wiki"] for row in rows}
    return rows_to_turns(rows), pages
