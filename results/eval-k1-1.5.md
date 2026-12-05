# 评测结果：eval-k1-1.5

命令：`uv run python -m ragqa.evaluate --sample 2000 --seed 0 --systems bm25 --k1 1.5 --skip-answers --name eval-k1-1.5`

问题数 2000（共 10570 个，种子 0，偏移 0），候选段落 2067 个，索引 paragraph（2067 个块）。
BM25 k1=1.5 b=0.75，RRF k=1，每路取 50 个候选融合，重排前 20 个。

## 检索

| 系统 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | 平均延迟 ms | P50 ms | P95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0.757 | 0.925 | 0.954 | 0.830 | 0.4 | 0.3 | 0.9 |

Recall@k 的 95% Wilson 置信区间：

- bm25：R@1 [0.738, 0.775]，R@5 [0.913, 0.936]，R@10 [0.943, 0.962]
