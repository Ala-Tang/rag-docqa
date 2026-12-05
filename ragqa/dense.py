"""向量检索：把所有块的向量放在一个矩阵里，用 NumPy 做精确的余弦相似度搜索。

余弦相似度 = 两个向量的点积除以各自的长度。建索引时先把每一行归一化成单位长度，
查询时就只剩一次矩阵乘向量。两千个段落、384 维，一次乘法远不到一毫秒，
所以这里不需要 HNSW 这类近似索引（什么时候需要，见 README）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """按行归一化。全零的行保持为零，不产生 NaN。"""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0.0, 1.0, norms)


class DenseIndex:
    def __init__(self, matrix: np.ndarray) -> None:
        if matrix.ndim != 2:
            raise ValueError("embedding matrix must be 2-dimensional")
        self.matrix = l2_normalize(matrix)

    def __len__(self) -> int:
        return self.matrix.shape[0]

    @property
    def dim(self) -> int:
        return self.matrix.shape[1]

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> list[tuple[int, float]]:
        """返回 [(块编号, 余弦相似度)]，从高到低。"""
        query = l2_normalize(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))[0]
        if query.shape[0] != self.dim:
            raise ValueError(f"query has {query.shape[0]} dimensions, index has {self.dim}")
        scores = self.matrix @ query
        top_k = min(top_k, len(self))
        if top_k <= 0:
            return []
        # argpartition 只保证前 top_k 个是最大的那些（O(n)），不排序；
        # 再对这 top_k 个排序，比对全部 n 个排序便宜。
        candidates = np.argpartition(-scores, top_k - 1)[:top_k]
        ordered = sorted(candidates.tolist(), key=lambda i: (-float(scores[i]), i))
        return [(i, float(scores[i])) for i in ordered]

    def save(self, path: Path) -> None:
        np.save(Path(path), self.matrix)

    @classmethod
    def load(cls, path: Path) -> "DenseIndex":
        return cls(np.load(Path(path)))
