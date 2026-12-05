"""评测指标：检索用 Recall@k 和 MRR@k，答案用 Exact Match 和 token F1。

这里每个问题只有一个标准段落，所以单个问题的 Recall@k 只有 0 或 1
（标准段落在不在前 k 个里），对所有问题取平均就是“命中率”。
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from collections.abc import Sequence


def recall_at_k(ranked_ids: Sequence[int], gold_id: int, k: int) -> float:
    return 1.0 if gold_id in ranked_ids[:k] else 0.0


def reciprocal_rank(ranked_ids: Sequence[int], gold_id: int, k: int) -> float:
    """标准段落排第 r 名得 1/r，前 k 名里没有得 0。对问题取平均就是 MRR@k。

    Recall@k 只问“在不在前 k 个里”，MRR 还关心排第几：排第 1 和排第 10 差十倍。
    """
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id == gold_id:
            return 1.0 / rank
    return 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """最近秩法的分位数，q 在 0 到 100 之间。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[rank - 1]


def wilson_interval(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """比例的 95% Wilson 置信区间。用来判断两个系统的差距是不是在抽样误差之内。"""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION = set(string.punctuation)


def normalize_answer(text: str) -> str:
    """SQuAD 官方评测的答案归一化：小写，去标点，去冠词，合并空白。

    定义必须和官方一致，EM / F1 才能和别人报的数字放在一起看。
    """
    text = text.lower()
    text = "".join(ch for ch in text if ch not in _PUNCTUATION)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold_answers: Sequence[str]) -> float:
    """归一化后和任意一个标准答案完全相同就算对。"""
    predicted = normalize_answer(prediction)
    return 1.0 if any(predicted == normalize_answer(gold) for gold in gold_answers) else 0.0


def _f1_single(prediction: str, gold: str) -> float:
    predicted_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not predicted_tokens or not gold_tokens:
        # 两边都为空算对，只有一边为空算错。
        return 1.0 if predicted_tokens == gold_tokens else 0.0
    # Counter 的交集按出现次数取较小值，重复的词不会被多算。
    overlap = sum((Counter(predicted_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    """按词计算的 F1，对多个标准答案取最高分。答对一部分也能得分。"""
    return max((_f1_single(prediction, gold) for gold in gold_answers), default=0.0)


def contains_answer(prediction: str, gold_answers: Sequence[str]) -> float:
    """回答（归一化后）里是否包含任一标准答案。用来评整句作答的生成器，EM/F1 会因为句子长而偏低。"""
    pred = normalize_answer(prediction)
    return float(bool(pred) and any(normalize_answer(g) and normalize_answer(g) in pred for g in gold_answers))
