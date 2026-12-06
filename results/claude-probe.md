# 评测结果：claude-probe

命令：`uv run python -m ragqa.evaluate --sample 3 --systems hybrid+rerank --claude --name claude-probe`

问题数 3（共 10570 个，种子 0，偏移 0），候选段落 2067 个，索引 paragraph（2067 个块）。
BM25 k1=1.0 b=0.75，RRF k=1，每路取 50 个候选融合，重排前 20 个。

## 检索

| 系统 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | 平均延迟 ms | P50 ms | P95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid+rerank | 1.000 | 1.000 | 1.000 | 1.000 | 1056.4 | 969.7 | 1378.2 |

Recall@k 的 95% Wilson 置信区间：

- hybrid+rerank：R@1 [0.438, 1.000]，R@5 [0.438, 1.000]，R@10 [0.438, 1.000]

## 抽取式基线的答案质量

每个问题给生成器前 5 个段落。EM / F1 按 SQuAD 官方定义计算，拒答按答错计。

| 生成器 | 段落来源 | EM | F1 | 拒答率 |
| --- | --- | --- | --- | --- |
| extractive-span | hybrid+rerank | 0.000 | 0.000 | 0.000 |
| extractive-span | 标准段落（假设检索全对） | 0.000 | 0.000 | 0.333 |
| extractive-sentence | 标准段落（假设检索全对） | 0.000 | 0.248 | 0.333 |
| claude | hybrid+rerank | 0.000 | 0.098 | 0.000 |
