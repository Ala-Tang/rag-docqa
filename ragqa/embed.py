"""向量化：把文本变成定长向量。

检索代码只依赖 Embedder 这个接口，所以测试里可以换成不需要模型文件的假实现。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from ragqa import config

# BGE 英文模型的检索指令：只加在查询前面，段落不加。
# 查询很短、段落很长，两者的分布不同；模型训练时就是这样区分的。
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        """返回形状为 (len(texts), dim) 的 float32 矩阵。"""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """返回形状为 (dim,) 的向量。"""
        ...


class FastEmbedEmbedder:
    """用 fastembed 在 CPU 上跑 ONNX 版的 bge-small-en-v1.5（384 维）。"""

    def __init__(
        self,
        model_name: str = config.EMBED_MODEL,
        cache_dir: Path = config.MODEL_CACHE_DIR,
        query_prefix: str = BGE_QUERY_PREFIX,
        batch_size: int = 32,
        allow_download: bool = False,
    ) -> None:
        # 放在函数里导入：没装模型、只跑单元测试时，不需要加载 onnxruntime。
        from fastembed import TextEmbedding

        self.name = model_name
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        # 默认只读本地缓存。联网下载只发生在 ragqa.download 里，
        # 服务和评测运行时不会偷偷访问网络。
        self._model = TextEmbedding(
            model_name=model_name,
            cache_dir=str(cache_dir),
            local_files_only=not allow_download,
        )

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        vectors = list(self._model.embed(list(texts), batch_size=self.batch_size))
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vectors = list(self._model.embed([self.query_prefix + text]))
        return np.asarray(vectors[0], dtype=np.float32)
