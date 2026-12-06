# 自适应路由 RAG 端到端评测

命令：`uv run --env-file .env python -m ragqa.eval_adaptive --per-type 3 --squad 2 --offset 60 --name adaptive-probe`

题目：MultiHop-RAG 每种题型 3 个（共 12 个，含 null 题 3 个，种子 0，偏移 60），加 SQuAD 2 个（种子 0，偏移 0）。两个题池各用各的索引。路由、拆题、回答、检查都用 claude-haiku-5-5（effort=low）。
单跳取 6 个块；多跳时原问题和每个子问题各取 4 个块，轮流合并、去重，最多 10 个。

准确率：MultiHop 的 null 题拒答才算对；其余题，归一化后标准答案出现在回答里算对（Yes/No 题看第一个词）；SQuAD 题任一标准答案出现在回答里算对。

## 路由器准确率（期望路线：MultiHop 的 null 题 → refuse，其余 MultiHop 题 → multi，SQuAD → single）

| 路由器 | 准确率 [95% CI] | 期望 single 判成 s/m/r | 期望 multi 判成 s/m/r | 期望 refuse 判成 s/m/r |
| --- | --- | --- | --- | --- |
| llm | 0.929 [0.685, 0.987] | 2/0/0 | 0/9/0 | 0/1/2 |
| rule | 0.929 [0.685, 0.987] | 2/0/0 | 0/9/0 | 0/1/2 |

## 系统对比：全部问题（14 题）

| 系统 | 准确率 [95% CI] | 有答案题准确率 | null 题拒答率 | 有答案题误拒率 | API 调用/题 | 输入 token/题 | 输出 token/题 | 每千题约 USD | 平均延迟 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always-single | 0.714 [0.454, 0.883] | 0.636 | 1.000 | 0.273 | 1.00 | 3412 | 186 | 0.43 | 4794 |
| always-multi | 0.857 [0.601, 0.960] | 0.818 | 1.000 | 0.091 | 2.00 | 5206 | 250 | 0.65 | 11904 |
| adaptive-llm | 0.857 [0.601, 0.960] | 0.818 | 1.000 | 0.091 | 2.57 | 5506 | 300 | 0.70 | 12110 |
| adaptive-rule | 0.857 [0.601, 0.960] | 0.818 | 1.000 | 0.091 | 1.57 | 4343 | 222 | 0.55 | 9716 |
| adaptive-llm+fallback | 0.786 [0.524, 0.924] | 0.727 | 1.000 | 0.091 | 3.29 | 8678 | 380 | 1.06 | 13401 |

## 系统对比：MultiHop-RAG（12 题）

| 系统 | 准确率 [95% CI] | 有答案题准确率 | null 题拒答率 | 有答案题误拒率 | API 调用/题 | 输入 token/题 | 输出 token/题 | 每千题约 USD | 平均延迟 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always-single | 0.667 [0.391, 0.862] | 0.556 | 1.000 | 0.333 | 1.00 | 3634 | 196 | 0.46 | 5059 |
| always-multi | 0.833 [0.552, 0.953] | 0.778 | 1.000 | 0.111 | 2.00 | 5710 | 261 | 0.70 | 12818 |
| adaptive-llm | 0.833 [0.552, 0.953] | 0.778 | 1.000 | 0.111 | 2.67 | 5895 | 319 | 0.75 | 13332 |
| adaptive-rule | 0.833 [0.552, 0.953] | 0.778 | 1.000 | 0.111 | 1.67 | 4720 | 237 | 0.59 | 10802 |
| adaptive-llm+fallback | 0.833 [0.552, 0.953] | 0.778 | 1.000 | 0.111 | 3.33 | 9291 | 399 | 1.13 | 14620 |

## 系统对比：SQuAD（2 题）

| 系统 | 准确率 [95% CI] | 有答案题准确率 | null 题拒答率 | 有答案题误拒率 | API 调用/题 | 输入 token/题 | 输出 token/题 | 每千题约 USD | 平均延迟 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always-single | 1.000 [0.342, 1.000] | 1.000 | — | 0.000 | 1.00 | 2076 | 127 | 0.27 | 3204 |
| always-multi | 1.000 [0.342, 1.000] | 1.000 | — | 0.000 | 2.00 | 2178 | 184 | 0.31 | 6421 |
| adaptive-llm | 1.000 [0.342, 1.000] | 1.000 | — | 0.000 | 2.00 | 3167 | 188 | 0.41 | 4775 |
| adaptive-rule | 1.000 [0.342, 1.000] | 1.000 | — | 0.000 | 1.00 | 2076 | 127 | 0.27 | 3204 |
| adaptive-llm+fallback | 0.500 [0.095, 0.905] | 0.500 | — | 0.000 | 3.00 | 5001 | 262 | 0.63 | 6092 |

## MultiHop-RAG 按题型的准确率

| 系统 | comparison_query | inference_query | temporal_query | null_query |
| --- | --- | --- | --- | --- |
| always-single | 1.000 | 0.667 | 0.000 | 1.000 |
| always-multi | 1.000 | 1.000 | 0.333 | 1.000 |
| adaptive-llm | 1.000 | 1.000 | 0.333 | 1.000 |
| adaptive-rule | 1.000 | 1.000 | 0.333 | 1.000 |
| adaptive-llm+fallback | 1.000 | 1.000 | 0.333 | 1.000 |

## 上下文里有没有证据（MultiHop 有答案的题）

| 路线 | 证据文章覆盖率 | 全部证据文章都在 |
| --- | --- | --- |
| 单跳（6 个块） | 0.593 | 0.111 |
| 多跳（最多 10 个块） | 0.852 | 0.667 |

## 忠实性兜底（adaptive-llm 之上）

检查了 10 个非拒答回答，兜底触发 3 次（无有效引用 0 次，检查器判为不支持 3 次）。触发后的答案换成抽取式基线挑出的原文句子。

## API 用量和花费

- 这张表用到的全部调用（每次调用算一次，含缓存命中的）：66 次，输入 181,340 token，输出 8,329 token（含思考 token），按 Haiku 5.5 公布价（输入 0.10、输出 0.50 美元 / 百万 token）约 0.022 美元。
- 其中本次运行真正发出的调用：66 次，输入 181,340，输出 8,329 token。
- 调用失败：0 次。

延迟 = 检索在本机 CPU 上实测的时间 + API 调用的等待时间（缓存里记下的那次调用的实际耗时）。填缓存那一遍是 4 线程并发调用的，单次调用的等待时间可能比串行时略长；机器上同时还有别的评测进程，检索时间也偏高，只适合横向比较。

## 三个请求的完整记录

### SQuAD 题，adaptive-llm（56e0c0c7231d4119001ac375，标准答案 'Dane'）

- 问题：What was Tesla's brother's name?
- 路由：single（claude:claude-haiku-5-5：The question asks for a single biographical fact about Nikola Tesla that is likely stated in one Wikipedia paragraph, so one search suffices.）
  - route 1413 ms token 1090/65 The question asks for a single biographical fact about Nikola Tesla that is likely stated in one Wikipedia paragraph, so
  - retrieve 1762 ms 查询="What was Tesla's brother's name?" 块=[153, 148, 152, 215, 164, 226] 分数=[5.3408, 0.7681, 0.337]
  - generate 1026 ms token 1836/27
- 回答：Dane；引用 [1]；拒答原因 None；兜底 None
- 合计：2 次 API，token 2926/92，4201 ms

### MultiHop 多跳题，adaptive-llm（mh2205，标准答案 'Yes'）

- 问题：Does the article from 'The Independent - Life and Style' about Taylor Swift being Time’s Person of the Year claim that she is open about her relationship with the same individual that 'The Independent - Life and Style' reports Travis Kelce invited to one of his games at Arrowhead Stadium?
- 路由：multi（claude:claude-haiku-5-5：Answering requires facts from two separate Independent - Life and Style articles (the Time Person of the Year piece and the Kelce game-invitation report) and comparing the individuals named in each, which is a cross-article comparison.）
- 子问题：What does The Independent - Life and Style article about Taylor Swift being Time's Person of the Year say about her being open about her relationship?；Who does The Independent - Life and Style report Travis Kelce invited to one of his games at Arrowhead Stadium?；Is the person Taylor Swift is reported as openly dating in The Independent - Life and Style's Time Person of the Year article the same individual Travis Kelce invited to an Arrowhead Stadium game according to The Independent - Life and Style?
  - route 4260 ms token 1173/89 Answering requires facts from two separate Independent - Life and Style articles (the Time Person of the Year piece and 
  - decompose 1551 ms token 506/177 What does The Independent - Life and Style article about Taylor Swift being Time's Person of the Year say about her bein
  - retrieve 2336 ms 查询="Does the article from 'The Independent - Life and Style' about Taylor Swift bein" 块=[574, 575, 576, 4345] 分数=[5.9194, 5.6094, 5.5467]
  - retrieve 2296 ms 查询='What does The Independent - Life and Style article about Taylor Swift being Time' 块=[576, 580, 574, 575] 分数=[7.7606, 7.4661, 7.2749]
  - retrieve 3144 ms 查询='Who does The Independent - Life and Style report Travis Kelce invited to one of ' 块=[569, 248, 251, 4345] 分数=[6.664, 6.1258, 6.0513]
  - retrieve 3400 ms 查询='Is the person Taylor Swift is reported as openly dating in The Independent - Lif' 块=[574, 4345, 2656, 4350] 分数=[5.4733, 4.8231, 4.7077]
  - generate 2414 ms token 4889/331
- 回答：Yes；引用 [2, 3, 4]；拒答原因 None；兜底 None
- 合计：3 次 API，token 6568/597，19401 ms

### MultiHop null 题，adaptive-llm（mh681，标准答案 'Insufficient information.'）

- 问题：Considering the information from an article in The New York Times detailing Houdini's most famous escape acts and a piece from The Guardian discussing Houdini's rivalry with spiritualists, which city, beginning with the letter 'B', is both the location of one of Houdini's most daring performances and the place where he had a notable public dispute with a prominent spiritualist?
- 路由：multi（claude:claude-haiku-5-5：The question requires combining facts from a New York Times article on Houdini's escapes and a Guardian article on his spiritualist rivalry to identify the city, so it spans two sources.）
- 子问题：Which city beginning with the letter B was the location of one of Harry Houdini's most daring escape performances, according to a New York Times article about Houdini's most famous escape acts?；Which city beginning with the letter B was the place where Harry Houdini had a notable public dispute with a prominent spiritualist, according to a Guardian article about Houdini's rivalry with spiritualists?
  - route 1463 ms token 1191/75 The question requires combining facts from a New York Times article on Houdini's escapes and a Guardian article on his s
  - decompose 1592 ms token 524/136 Which city beginning with the letter B was the location of one of Harry Houdini's most daring escape performances, accor
  - retrieve 2624 ms 查询='Considering the information from an article in The New York Times detailing Houd' 块=[4707, 4690, 4702, 4706] 分数=[-3.2593, -3.4375, -5.037]
  - retrieve 2491 ms 查询="Which city beginning with the letter B was the location of one of Harry Houdini'" 块=[4679, 3876, 4702, 5470] 分数=[-8.5296, -8.6648, -8.7958]
  - retrieve 3039 ms 查询='Which city beginning with the letter B was the place where Harry Houdini had a n' 块=[4828, 7585, 7265, 4826] 分数=[-9.5164, -9.6265, -9.6918]
  - generate 1223 ms token 4743/22
- 回答：（拒答）；引用 []；拒答原因 generator；兜底 None
- 合计：3 次 API，token 6458/233，12431 ms
