# 评测结果：claude-500

命令：`uv run python -m ragqa.evaluate --sample 500 --systems hybrid+rerank --claude --name claude-500`

问题数 500（共 10570 个，种子 0，偏移 0），候选段落 2067 个，索引 paragraph（2067 个块）。
BM25 k1=1.0 b=0.75，RRF k=1，每路取 50 个候选融合，重排前 20 个。

## 检索

| 系统 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | 平均延迟 ms | P50 ms | P95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid+rerank | 0.878 | 0.980 | 0.988 | 0.922 | 913.3 | 851.7 | 1413.6 |

Recall@k 的 95% Wilson 置信区间：

- hybrid+rerank：R@1 [0.846, 0.904]，R@5 [0.964, 0.989]，R@10 [0.974, 0.994]

## 抽取式基线的答案质量

每个问题给生成器前 5 个段落。EM / F1 按 SQuAD 官方定义计算，拒答按答错计。

| 生成器 | 段落来源 | EM | F1 | 拒答率 |
| --- | --- | --- | --- | --- |
| extractive-span | hybrid+rerank | 0.148 | 0.231 | 0.004 |
| extractive-span | 标准段落（假设检索全对） | 0.170 | 0.263 | 0.050 |
| extractive-sentence | 标准段落（假设检索全对） | 0.002 | 0.179 | 0.050 |
| claude | hybrid+rerank | 0.000 | 0.200 | 0.020 |
