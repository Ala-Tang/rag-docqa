"""重排：对第一阶段召回的少量候选，用更准但更慢的模型重新打分。

向量检索是“双塔”结构：问题和段落各自编码，只在最后算一次相似度，
所以段落向量可以提前算好。交叉编码器把问题和段落拼在一起送进模型，
每一层都能互相看到对方，判断更准，但每个候选都要完整跑一遍模型，
不能提前算，所以只能用在前几十个候选上。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from ragqa import config


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """给每个候选一个相关性分数，越大越相关。长度和 texts 相同。"""
        ...


class CrossEncoderReranker:
    """用 fastembed 在 CPU 上跑 ONNX 版的 ms-marco-MiniLM-L-6-v2。"""

    def __init__(
        self,
        model_name: str = config.RERANK_MODEL,
        cache_dir: Path = config.MODEL_CACHE_DIR,
        allow_download: bool = False,
    ) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model_name
        self._model = TextCrossEncoder(
            model_name=model_name,
            cache_dir=str(cache_dir),
            local_files_only=not allow_download,
        )

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        # 模型输出的是没有归一化的 logit，只能用来比较大小，不是概率。
        return [float(value) for value in self._model.rerank(query, list(texts))]


def load_reranker_if_available() -> Reranker | None:
    """模型文件不在本地缓存里就返回 None，调用方据此跳过重排这一步。"""
    try:
        return CrossEncoderReranker()
    except Exception:  # noqa: BLE001 - fastembed 在缺文件时抛的异常类型不固定
        return None
