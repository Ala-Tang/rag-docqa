# 评测结果：eval-rrf-60

命令：`uv run python -m ragqa.evaluate --sample 2000 --seed 0 --systems hybrid --rrf-k 60 --skip-answers --name eval-rrf-60`

问题数 2000（共 10570 个，种子 0，偏移 0），候选段落 2067 个，索引 paragraph（2067 个块）。
BM25 k1=1.0 b=0.75，RRF k=60，每路取 50 个候选融合，重排前 20 个。

## 检索

| 系统 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | 平均延迟 ms | P50 ms | P95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid | 0.764 | 0.945 | 0.977 | 0.844 | 9.7 | 9.3 | 12.7 |

Recall@k 的 95% Wilson 置信区间：

- hybrid：R@1 [0.745, 0.783]，R@5 [0.934, 0.954]，R@10 [0.969, 0.982]
