# 自适应路由 RAG 端到端评测

命令：`uv run --env-file .env python -m ragqa.eval_adaptive --per-type 50 --squad 100 --name adaptive`

题目：MultiHop-RAG 每种题型 50 个（共 200 个，含 null 题 50 个，种子 0，偏移 0），加 SQuAD 100 个（种子 0，偏移 0）。两个题池各用各的索引。路由、拆题、回答、检查都用 claude-haiku-5-5（effort=low）。
单跳取 6 个块；多跳时原问题和每个子问题各取 4 个块，轮流合并、去重，最多 10 个。

准确率：MultiHop 的 null 题拒答才算对；其余题，归一化后标准答案出现在回答里算对（Yes/No 题看第一个词）；SQuAD 题任一标准答案出现在回答里算对。

## 路由器准确率（期望路线：MultiHop 的 null 题 → refuse，其余 MultiHop 题 → multi，SQuAD → single）

| 路由器 | 准确率 [95% CI] | 期望 single 判成 s/m/r | 期望 multi 判成 s/m/r | 期望 refuse 判成 s/m/r |
| --- | --- | --- | --- | --- |
| llm | 0.917 [0.880, 0.943] | 87/4/9 | 3/147/0 | 0/9/41 |
| rule | 0.950 [0.919, 0.969] | 97/3/0 | 0/150/0 | 0/12/38 |

## 系统对比：全部问题（300 题）

| 系统 | 准确率 [95% CI] | 有答案题准确率 | null 题拒答率 | 有答案题误拒率 | API 调用/题 | 输入 token/题 | 输出 token/题 | 每千题约 USD | 平均延迟 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always-single | 0.597 [0.540, 0.651] | 0.516 | 1.000 | 0.456 | 1.00 | 3173 | 102 | 0.37 | 3415 |
| always-multi | 0.757 [0.705, 0.802] | 0.708 | 1.000 | 0.240 | 2.00 | 4622 | 225 | 0.57 | 9176 |
| adaptive-llm | 0.733 [0.681, 0.780] | 0.680 | 1.000 | 0.280 | 2.37 | 4783 | 258 | 0.61 | 8098 |
| adaptive-rule | 0.757 [0.705, 0.802] | 0.708 | 1.000 | 0.248 | 1.42 | 3784 | 189 | 0.47 | 6834 |
| adaptive-llm+fallback | 0.667 [0.612, 0.718] | 0.600 | 1.000 | 0.284 | 2.97 | 6940 | 329 | 0.86 | 9081 |

## 系统对比：MultiHop-RAG（200 题）

| 系统 | 准确率 [95% CI] | 有答案题准确率 | null 题拒答率 | 有答案题误拒率 | API 调用/题 | 输入 token/题 | 输出 token/题 | 每千题约 USD | 平均延迟 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always-single | 0.455 [0.387, 0.524] | 0.273 | 1.000 | 0.700 | 1.00 | 3576 | 122 | 0.42 | 3747 |
| always-multi | 0.695 [0.628, 0.755] | 0.593 | 1.000 | 0.353 | 2.00 | 5642 | 279 | 0.70 | 10693 |
| adaptive-llm | 0.690 [0.623, 0.750] | 0.587 | 1.000 | 0.360 | 2.58 | 5541 | 324 | 0.72 | 10089 |
| adaptive-rule | 0.695 [0.628, 0.755] | 0.593 | 1.000 | 0.353 | 1.62 | 4488 | 251 | 0.57 | 8814 |
| adaptive-llm+fallback | 0.600 [0.531, 0.665] | 0.467 | 1.000 | 0.367 | 3.06 | 7880 | 398 | 0.99 | 10968 |

## 系统对比：SQuAD（100 题）

| 系统 | 准确率 [95% CI] | 有答案题准确率 | null 题拒答率 | 有答案题误拒率 | API 调用/题 | 输入 token/题 | 输出 token/题 | 每千题约 USD | 平均延迟 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always-single | 0.880 [0.802, 0.930] | 0.880 | — | 0.090 | 1.00 | 2367 | 62 | 0.27 | 2750 |
| always-multi | 0.880 [0.802, 0.930] | 0.880 | — | 0.070 | 2.00 | 2580 | 116 | 0.32 | 6143 |
| adaptive-llm | 0.820 [0.733, 0.883] | 0.820 | — | 0.160 | 1.95 | 3268 | 125 | 0.39 | 4118 |
| adaptive-rule | 0.880 [0.802, 0.930] | 0.880 | — | 0.090 | 1.03 | 2375 | 64 | 0.27 | 2876 |
| adaptive-llm+fallback | 0.800 [0.711, 0.867] | 0.800 | — | 0.160 | 2.79 | 5059 | 191 | 0.60 | 5305 |

## MultiHop-RAG 按题型的准确率

| 系统 | comparison_query | inference_query | temporal_query | null_query |
| --- | --- | --- | --- | --- |
| always-single | 0.320 | 0.420 | 0.080 | 1.000 |
| always-multi | 0.580 | 0.900 | 0.300 | 1.000 |
| adaptive-llm | 0.580 | 0.880 | 0.300 | 1.000 |
| adaptive-rule | 0.580 | 0.900 | 0.300 | 1.000 |
| adaptive-llm+fallback | 0.480 | 0.820 | 0.100 | 1.000 |

## 上下文里有没有证据（MultiHop 有答案的题）

| 路线 | 证据文章覆盖率 | 全部证据文章都在 |
| --- | --- | --- |
| 单跳（6 个块） | 0.525 | 0.147 |
| 多跳（最多 10 个块） | 0.810 | 0.573 |

## 忠实性兜底（adaptive-llm 之上）

检查了 180 个非拒答回答，兜底触发 28 次（无有效引用 0 次，检查器判为不支持 28 次）。触发后的答案换成抽取式基线挑出的原文句子。

## API 用量和花费

- 这张表用到的全部调用（每次调用算一次，含缓存命中的）：1380 次，输入 3,329,473 token，输出 141,478 token（含思考 token），按 Haiku 5.5 公布价（输入 0.10、输出 0.50 美元 / 百万 token）约 0.404 美元。
- 其中本次运行真正发出的调用：1370 次，输入 3,315,116，输出 140,584 token。
- 调用失败：0 次。

延迟 = 检索在本机 CPU 上实测的时间 + API 调用的等待时间（缓存里记下的那次调用的实际耗时）。填缓存那一遍是 4 线程并发调用的，单次调用的等待时间可能比串行时略长；机器上同时还有别的评测进程，检索时间也偏高，只适合横向比较。

## 三个请求的完整记录

### SQuAD 题，adaptive-llm（56e0c0c7231d4119001ac375，标准答案 'Dane'）

- 问题：What was Tesla's brother's name?
- 路由：single（claude:claude-haiku-5-5：The question asks for a single biographical fact about Nikola Tesla that is likely stated in one Wikipedia paragraph, so one search suffices.）
  - route 1413 ms token 1090/65 The question asks for a single biographical fact about Nikola Tesla that is likely stated in one Wikipedia paragraph, so
  - retrieve 1327 ms 查询="What was Tesla's brother's name?" 块=[153, 148, 152, 215, 164, 226] 分数=[5.3408, 0.7681, 0.337]
  - generate 1026 ms token 1836/27
- 回答：Dane；引用 [1]；拒答原因 None；兜底 None
- 合计：2 次 API，token 2926/92，3766 ms

### MultiHop 多跳题，adaptive-llm（mh1595，标准答案 'Yes'）

- 问题：Does the TechCrunch article suggest that Caroline Ellison acted under the instruction of Sam Bankman-Fried in misusing customer funds, while The Verge article implies that Sam Bankman-Fried set a condition for withdrawal permissions based on FTX's total trading revenue, and does another TechCrunch article allege that Sam Bankman-Fried's motive for committing fraud was personal gain?
- 路由：multi（claude:claude-haiku-5-5：Answering requires cross-checking claims across several articles from TechCrunch and The Verge (both in the source list) and comparing what they report about Caroline Ellison, SBF, and motive, so it cannot be settled by one search.）
- 子问题：Does the TechCrunch article suggest that Caroline Ellison acted under the instruction of Sam Bankman-Fried in misusing customer funds?；Does The Verge article imply that Sam Bankman-Fried set a condition for withdrawal permissions based on FTX's total trading revenue?；Does another TechCrunch article allege that Sam Bankman-Fried's motive for committing fraud was personal gain?
  - route 2534 ms token 1213/90 Answering requires cross-checking claims across several articles from TechCrunch and The Verge (both in the source list)
  - decompose 1415 ms token 546/152 Does the TechCrunch article suggest that Caroline Ellison acted under the instruction of Sam Bankman-Fried in misusing c
  - retrieve 1874 ms 查询='Does the TechCrunch article suggest that Caroline Ellison acted under the instru' 块=[1304, 765, 2472, 2665] 分数=[4.1322, 3.768, 3.6422]
  - retrieve 1655 ms 查询='Does the TechCrunch article suggest that Caroline Ellison acted under the instru' 块=[4288, 4290, 364, 4298] 分数=[4.3993, 4.136, 3.9193]
  - retrieve 1808 ms 查询='Does The Verge article imply that Sam Bankman-Fried set a condition for withdraw' 块=[1883, 1277, 2480, 4448] 分数=[4.2117, 3.1304, 2.9871]
  - retrieve 1824 ms 查询="Does another TechCrunch article allege that Sam Bankman-Fried's motive for commi" 块=[1305, 760, 4290, 120] 分数=[3.7374, 3.2464, 2.8682]
  - generate 1250 ms token 4957/22
- 回答：（拒答）；引用 []；拒答原因 generator；兜底 None
- 合计：3 次 API，token 6716/264，12361 ms

### MultiHop null 题，adaptive-llm（mh2026，标准答案 'Insufficient information.'）

- 问题：Considering the information from an article in The New York Times about the decline in bee populations affecting pollination and a separate article from The Guardian discussing the impact of climate change on the blooming periods of flowers, which letter represents the first initial of the scientist who has conducted extensive research on both phenomena and has proposed a widely-recognized theory linking these issues?
- 路由：multi（claude:claude-haiku-5-5：The question requires combining facts from a New York Times article on bee decline and a Guardian article on flowering periods to identify a scientist, which needs two or more sources.）
- 子问题：Which scientist has conducted extensive research on bee population decline affecting pollination, as covered by The New York Times?；Which scientist has conducted extensive research on climate change effects on flower blooming periods, as covered by The Guardian?；Which scientist has proposed a widely recognized theory linking bee population decline and climate change effects on flowering times?
  - route 1347 ms token 1189/69 The question requires combining facts from a New York Times article on bee decline and a Guardian article on flowering p
  - decompose 1531 ms token 522/126 Which scientist has conducted extensive research on bee population decline affecting pollination, as covered by The New 
  - retrieve 989 ms 查询='Considering the information from an article in The New York Times about the decl' 块=[3526, 3513, 7191, 1755] 分数=[-9.0384, -9.1127, -9.2045]
  - retrieve 885 ms 查询='Which scientist has conducted extensive research on bee population decline affec' 块=[3513, 6842, 3519, 3511] 分数=[-8.3657, -9.0922, -9.32]
  - retrieve 1120 ms 查询='Which scientist has conducted extensive research on climate change effects on fl' 块=[3519, 2132, 3506, 3507] 分数=[-4.0198, -4.3587, -5.3164]
  - retrieve 1039 ms 查询='Which scientist has proposed a widely recognized theory linking bee population d' 块=[3519, 3506, 3515, 3510] 分数=[-6.6785, -7.1575, -7.3935]
  - generate 1097 ms token 4747/22
- 回答：（拒答）；引用 []；拒答原因 generator；兜底 None
- 合计：3 次 API，token 6458/217，8008 ms
