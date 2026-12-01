"""精确向量搜索能撑到多大的语料？用随机向量量一下单次查询的耗时。

    uv run python -m ragqa.bench_dense

只量“矩阵乘向量 + 取前 10”这一步，不包括把查询变成向量的时间。
随机向量和真实向量的搜索耗时一样（运算量只取决于行数和维数），但没有检索质量可言。
"""

from __future__ import annotations

import time

import numpy as np

from ragqa.dense import DenseIndex
from ragqa.metrics import mean


def main() -> None:
    rng = np.random.default_rng(0)
    dim = 384
    queries = rng.standard_normal((20, dim), dtype=np.float32)
    print("| 向量数 | 矩阵内存 MB | 单次查询 ms |")
    print("| --- | --- | --- |")
    for count in (2_067, 100_000, 1_000_000):
        index = DenseIndex(rng.standard_normal((count, dim), dtype=np.float32))
        index.search(queries[0], top_k=10)  # 预热
        timings = []
        for query in queries:
            started = time.perf_counter()
            index.search(query, top_k=10)
            timings.append((time.perf_counter() - started) * 1000.0)
        print(f"| {count} | {index.matrix.nbytes / 1e6:.0f} | {mean(timings):.2f} |")


if __name__ == "__main__":
    main()
