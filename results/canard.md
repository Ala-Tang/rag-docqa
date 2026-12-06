# CANARD 多轮对话检索评测（真人数据）

命令：`uv run --with pyarrow --env-file .env python -m ragqa.eval_canard --rerank-sample 0 --max-new-calls 0`

数据：CANARD 测试集（带维基原文的版本）5571 轮、771 段对话。语料 14249 块：771 个标准小节 + 13478 块同一批 608 个维基页面里的其他内容（干扰项，约 300 词一块）。一轮的标准答案是它所在对话依据的那个小节。
Haiku 改写只在固定抽样上跑：非首轮 1000 个（种子 0），模型 claude-haiku-5-5，effort low。
“改写改动大”：人写的改写和原话按词 F1 < 0.6。

## 主表：抽样的 1000 个非首轮，hybrid（不重排）

| 查询 | Recall@1 [95% CI] | Recall@5 | MRR@10 | 题数 |
| --- | --- | --- | --- | --- |
| (a) 原话 | 0.088 [0.072, 0.107] | 0.164 | 0.119 | 1000 |
| (b) 标题+小节+最近 3 轮问答直接拼接 | 0.844 [0.820, 0.865] | 0.991 | 0.908 | 1000 |
| (b') 同上，但只拼问题、不拼答案 | 0.516 [0.485, 0.547] | 0.877 | 0.664 | 1000 |
| (e) 规则：页面标题 + 原话 | 0.171 [0.149, 0.196] | 0.518 | 0.323 | 1000 |
| (e') 规则：页面标题 + 小节标题 + 原话 | 0.396 [0.366, 0.427] | 0.832 | 0.569 | 1000 |
| (c) Claude Haiku 改写 | 0.428 [0.398, 0.459] | 0.813 | 0.587 | 1000 |
| (d) 人写的改写（上限） | 0.381 [0.351, 0.412] | 0.697 | 0.514 | 1000 |

同一批里“改写改动大”的子集：

| 查询 | Recall@1 [95% CI] | Recall@5 | MRR@10 | 题数 |
| --- | --- | --- | --- | --- |
| (a) 原话 | 0.012 [0.004, 0.034] | 0.043 | 0.021 | 258 |
| (b) 标题+小节+最近 3 轮问答直接拼接 | 0.860 [0.813, 0.897] | 0.988 | 0.917 | 258 |
| (b') 同上，但只拼问题、不拼答案 | 0.516 [0.455, 0.576] | 0.829 | 0.649 | 258 |
| (e) 规则：页面标题 + 原话 | 0.074 [0.048, 0.112] | 0.384 | 0.213 | 258 |
| (e') 规则：页面标题 + 小节标题 + 原话 | 0.360 [0.304, 0.421] | 0.795 | 0.538 | 258 |
| (c) Claude Haiku 改写 | 0.523 [0.462, 0.583] | 0.891 | 0.670 | 258 |
| (d) 人写的改写（上限） | 0.543 [0.482, 0.602] | 0.864 | 0.680 | 258 |

## 全部轮次，hybrid（不重排），不调用 API 的查询

| 查询 | 子集 | Recall@1 [95% CI] | Recall@5 | MRR@10 | 题数 |
| --- | --- | --- | --- | --- | --- |
| (a) 原话 | 全部 | 0.092 [0.085, 0.100] | 0.188 | 0.130 | 5571 |
| (b) 标题+小节+最近 3 轮问答直接拼接 | 全部 | 0.788 [0.777, 0.799] | 0.961 | 0.863 | 5571 |
| (b') 同上，但只拼问题、不拼答案 | 全部 | 0.511 [0.498, 0.524] | 0.872 | 0.658 | 5571 |
| (e) 规则：页面标题 + 原话 | 全部 | 0.191 [0.181, 0.202] | 0.552 | 0.344 | 5571 |
| (e') 规则：页面标题 + 小节标题 + 原话 | 全部 | 0.402 [0.389, 0.415] | 0.820 | 0.571 | 5571 |
| (d) 人写的改写（上限） | 全部 | 0.371 [0.359, 0.384] | 0.700 | 0.508 | 5571 |
| (a) 原话 | 首轮 | 0.187 [0.161, 0.216] | 0.362 | 0.261 | 771 |
| (b) 标题+小节+最近 3 轮问答直接拼接 | 首轮 | 0.355 [0.322, 0.390] | 0.782 | 0.528 | 771 |
| (b') 同上，但只拼问题、不拼答案 | 首轮 | 0.355 [0.322, 0.390] | 0.782 | 0.528 | 771 |
| (e) 规则：页面标题 + 原话 | 首轮 | 0.243 [0.214, 0.274] | 0.646 | 0.408 | 771 |
| (e') 规则：页面标题 + 小节标题 + 原话 | 首轮 | 0.355 [0.322, 0.390] | 0.782 | 0.528 | 771 |
| (d) 人写的改写（上限） | 首轮 | 0.256 [0.226, 0.287] | 0.602 | 0.398 | 771 |
| (a) 原话 | 非首轮 | 0.077 [0.069, 0.085] | 0.160 | 0.109 | 4800 |
| (b) 标题+小节+最近 3 轮问答直接拼接 | 非首轮 | 0.858 [0.848, 0.867] | 0.990 | 0.916 | 4800 |
| (b') 同上，但只拼问题、不拼答案 | 非首轮 | 0.536 [0.522, 0.550] | 0.886 | 0.679 | 4800 |
| (e) 规则：页面标题 + 原话 | 非首轮 | 0.183 [0.172, 0.194] | 0.537 | 0.334 | 4800 |
| (e') 规则：页面标题 + 小节标题 + 原话 | 非首轮 | 0.410 [0.396, 0.424] | 0.826 | 0.578 | 4800 |
| (d) 人写的改写（上限） | 非首轮 | 0.390 [0.376, 0.404] | 0.715 | 0.525 | 4800 |
| (a) 原话 | 改写改动大 | 0.026 [0.019, 0.036] | 0.051 | 0.037 | 1389 |
| (b) 标题+小节+最近 3 轮问答直接拼接 | 改写改动大 | 0.874 [0.856, 0.890] | 0.987 | 0.924 | 1389 |
| (b') 同上，但只拼问题、不拼答案 | 改写改动大 | 0.531 [0.504, 0.557] | 0.873 | 0.670 | 1389 |
| (e) 规则：页面标题 + 原话 | 改写改动大 | 0.122 [0.106, 0.140] | 0.449 | 0.263 | 1389 |
| (e') 规则：页面标题 + 小节标题 + 原话 | 改写改动大 | 0.410 [0.385, 0.436] | 0.813 | 0.573 | 1389 |
| (d) 人写的改写（上限） | 改写改动大 | 0.544 [0.517, 0.570] | 0.867 | 0.677 | 1389 |

## 没有做重排

交叉编码器重排在这台机器上每个查询要好几秒（运行时另一个任务占满了 CPU，实测每分钟只能重排 4 到 6 个查询），1,000 个 × 5 种查询要十几个小时，所以这次只报不重排的 hybrid。重排会改变绝对数字，各查询之间的高低可能也会变。

## 改写和人写改写有多像（抽样那一批，不调用 API 的指标）

| 查询 | 按词 F1 | ROUGE-L | 完全一致 |
| --- | --- | --- | --- |
| (a) 原话 | 0.694 | 0.692 | 0.087 |
| (e) 规则：页面标题 + 原话 | 0.727 | 0.625 | 0.000 |
| (e') 规则：页面标题 + 小节标题 + 原话 | 0.649 | 0.536 | 0.000 |
| (b') 同上，但只拼问题、不拼答案 | 0.396 | 0.321 | 0.000 |
| (b) 标题+小节+最近 3 轮问答直接拼接 | 0.272 | 0.216 | 0.000 |
| (c) Claude Haiku 改写 | 0.708 | 0.676 | 0.136 |

Haiku 改写失败退回原话：{}。所有 CANARD 运行累计调用 1000 次，输入 837776 token，输出 37881 token（含思考），按公布价格估算约 $0.1027（缓存命中的不计）。

## Haiku 改写救回来的例子（原话没排第 1，改写排第 1）

- 话题：Anna Politkovskaya — The murder remains unsolved, 2016；上一轮：Q: Did they have any clues?  A: probably FSB) are known to have targeted the webmail account of the murdered Russian journalist Anna Politkovskaya.
  - 原话：How did they target her email?
  - Haiku：How did they target Anna Politkovskaya's webmail account?
  - 人写：How did FSB target the murdered journalist Anna Politkovskaya's email?
  - 标准小节名次（hybrid）：raw >10，concat 1，concat_q 1，title 4，topic 1，haiku 1，human 2
- 话题：Anna Politkovskaya — The murder remains unsolved, 2016；上一轮：Q: How did they target her email?  A: On 5 December 2005, RFIS initiated an attack against the account annapolitovskaya@US Provider1, by deploying malicious software
  - 原话：Did they get into trouble for that?
  - Haiku：Did the people or agency responsible for targeting Anna Politkovskaya's email account in December 2005 get into trouble for that?
  - 人写：Did FSB get into trouble for attacking the email account of Anna Politkovskaya's?
  - 标准小节名次（hybrid）：raw >10，concat 1，concat_q 1，title 10，topic 3，haiku 1，human 3
- 话题：Anna Politkovskaya — The murder remains unsolved, 2016；上一轮：Q: Did they get into trouble for that?  A: I don't know.
  - 原话：Did they have any murder suspects?
  - Haiku：Did investigators have any murder suspects in the 2006 murder of Russian journalist Anna Politkovskaya?
  - 人写：Did FSB have any Anna Politkovskaya's murder suspects?
  - 标准小节名次（hybrid）：raw >10，concat 1，concat_q 2，title 7，topic 5，haiku 1，human 4
- 话题：Superstar Billy Graham — Return to WWWF (1977-1981)；上一轮：Q: What happened after he defeated Bruno?  A: Graham held the title for nine and a half months.
  - 原话：Who took the title after?
  - Haiku：Who took the WWWF Heavyweight Championship from Billy Graham after he held the title for nine and a half months in 1977-1981?
  - 人写：Who took the title after Superstar Billy Graham?
  - 标准小节名次（hybrid）：raw >10，concat 1，concat_q 3，title 8，topic 3，haiku 1，human 9

## Haiku 改写没救回来的例子（改写前 5 都没有，人写的排第 1）

- 话题：John Dewey — A teacher's knowledge；上一轮：Q: In what year did he write about his teaching philosophy?  A: I don't know.
  - 原话：Is there anything else significant in the article about a teacher's knowledge?
  - Haiku：Is there anything else significant in the article about a teacher's knowledge by John Dewey?
  - 人写：Other than John Dewey's passion about teaching, is there anything else significant in the article about a teacher's knowledge?
  - 标准小节名次（hybrid）：raw 2，concat 1，concat_q 3，title 7，topic 5，haiku 6，human 1
- 话题：Joe McCarthy (manager) — Coaching style；上一轮：Q: did he have any troubles or conflicts?  A: Ruth and McCarthy's relationship was lukewarm at best, and chilled considerably in 1934 when Ruth began openly campaigning to become manager.
  - 原话：what else was special about his coaching style?
  - Haiku：What else was special about Joe McCarthy's coaching style as a baseball manager?
  - 人写：Besides McCarthy's low-key approach, what else was special about the coaching style?
  - 标准小节名次（hybrid）：raw >10，concat 1，concat_q 5，title 4，topic 4，haiku 6，human 1
- 话题：Revolver (Beatles album) — Background；上一轮：Q: what is the most important fact stated in this article?  A: Music journalist Carol Clerk describes Revolver as having been "decisively informed by acid", following John Lennon and George Harrison's continued ex
  - 原话：Are there any other interesting aspects about this article?
  - Haiku：Are there any other interesting aspects about the Revolver (Beatles album) article?
  - 人写：Are there any other interesting aspects about this article about the Beatles album Revolver other than music journalist Carol Clerk's description of the album as having been "decisively informed by acid", following John Lennon and George Harrison's continued experimentation with the drug LSD?
  - 标准小节名次（hybrid）：raw >10，concat 1，concat_q >10，title 10，topic 10，haiku 9，human 1
- 话题：Robert Rauschenberg — Exhibitions；上一轮：Q: Has any of his art gone up for sale?  A: I don't know.
  - 原话：Has he worked with any other artists?
  - Haiku：Did Robert Rauschenberg work with any other artists?
  - 人写：Has Robert Rauschenberg worked with any other artists besides National Collection of Fine Arts?
  - 标准小节名次（hybrid）：raw >10，concat 2，concat_q 1，title 9，topic 1，haiku 8，human 1
