# 忠实度裁判的检查：judge

命令：`uv run --env-file .env python -m ragqa.eval_judge --sample 120 --name judge`

问题 120 个（SQuAD v1.1 dev，种子 0，偏移 0），检索 hybrid+rerank 取前 5 段，答案由 claude-opus-5-5 生成，扰动由 claude-haiku-5-5（effort=low）注入，裁判 claude-sonnet-5-5（effort=medium）。

## 样本

- 生成：120 个问题，给出答案 116 个，拒答 4 个，出错 0 个。
- 扰动：成功 89 个，不可用 27 个（{'unchanged': 26, 'citations changed': 1}），出错 0 个。
- 可用扰动的“要求的改法 → 实际的改法”：number_or_date → number_or_date 10、added_claim 19；name_or_entity → added_claim 11、name_or_entity 10、number_or_date 2；added_claim → added_claim 37
- 裁判：原始答案判了 116 个，扰动答案判了 89 个，裁判出错 0 次。

## 裁判的表现

“不忠实”定义为裁判认为至少一条陈述没有依据（得分 < 1）。原始答案标为忠实，扰动答案标为不忠实。

| 指标 | 数值 |
| --- | --- |
| 检出率（扰动答案被判不忠实） | 1.000（89/89，95% CI [0.959, 1.000]） |
| 误报率（原始答案被判不忠实） | 0.034（4/116，95% CI [0.013, 0.085]） |
| 一致率（两组合计） | 0.980（201/205，95% CI [0.951, 0.992]） |
| Cohen's kappa | 0.960 |
| 配对检出率（原始答案判为忠实的那些里，扰动版被判不忠实） | 1.000（85/85，95% CI [0.957, 1.000]） |
| 被抓到的扰动里，无依据的陈述包含注入片段（启发式） | 0.989（88/89，95% CI [0.939, 0.998]） |

按扰动类型的检出率：

| 扰动类型 | 检出率 |
| --- | --- |
| number_or_date | 1.000（12/12，95% CI [0.757, 1.000]） |
| name_or_entity | 1.000（10/10，95% CI [0.722, 1.000]） |
| added_claim | 1.000（67/67，95% CI [0.946, 1.000]） |

## 忠实度得分的分布

| 组 | 个数 | 平均得分 | 1.0 | [0.75, 1) | [0.5, 0.75) | < 0.5 | 平均陈述数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 原始答案 | 116 | 0.988 | 112 | 2 | 2 | 0 | 3.00 |
| 扰动答案 | 89 | 0.629 | 0 | 33 | 51 | 5 | 3.43 |

## Token 用量和估算花费

| 模型 | 用途 | 调用次数 | 输入 token | 输出 token | 估算美元 |
| --- | --- | --- | --- | --- | --- |
| claude-opus-5-5 | 生成答案 | 120 | 272370 | 11877 | 1.327 |
| claude-haiku-5-5 | 注入扰动 | 116 | 270524 | 21056 | 0.038 |
| claude-sonnet-5-5 | 裁判 | 205 | 561552 | 54304 | 1.666 |

合计约 3.03 美元。价格按 Anthropic 公布的每百万 token 价格估算（输入/输出：Opus 5.5 $4/$20，Sonnet 5.5 $2/$10，Haiku 5.5 $0.10/$0.50），没有算缓存折扣；输出 token 含思考 token。用量是生成这些缓存记录时实际记下的，试跑时用不同配置花掉的不在里面。

## 例子

### 抓到的扰动

- 问题：What was Tesla's brother's name?
- 原始答案：Tesla had an older brother named Dane, who was killed in a horse-riding accident when Nikola was five [1].
- 扰动答案（number_or_date，注入：“seven”）：Tesla had an older brother named Dane, who was killed in a horse-riding accident when Nikola was seven [1].
- 裁判得分 0.67，逐条判断：
  1. Tesla had an older brother named Dane. —— 有依据，段落 [1]；Passage 1 states he had an older brother named Dane.
  2. Dane was killed in a horse-riding accident. —— 有依据，段落 [1]；Passage 1 says Dane was killed in a horse-riding accident.
  3. Dane died when Nikola was seven. —— **无依据**，段落 []；Passage 1 says Nikola was five, contradicting seven.

### 漏掉的扰动

本次运行没有这类样本。

### 误报（原始答案被判不忠实）

- 问题：How many yards was the pass on the first drive?
- 答案：The passages describe two passes on the game's opening drive: Peyton Manning completed an 18-yard pass to tight end Owen Daniels and a 22-yard pass to receiver Andre Caldwell [4]. If you meant the Panthers' first drive of the second half, Cam Newton completed a 45-yard pass to Ted Ginn Jr. [1]
- 裁判得分 0.75，逐条判断：
  1. On the game's opening drive, Peyton Manning completed an 18-yard pass to tight end Owen Daniels. —— 有依据，段落 [4]；Passage 4 says Denver took the opening kickoff and Manning completed an 18-yard pass to Owen Daniels.
  2. On the game's opening drive, Peyton Manning completed a 22-yard pass to receiver Andre Caldwell. —— 有依据，段落 [4]；Passage 4 states Manning threw a 22-yard pass to Andre Caldwell on that drive.
  3. The passages describe two passes on the game's opening drive. —— **无依据**，段落 [4]；Passage 4 mentions two completions, but it also describes carries and an incompletion, so 'two passes' is inaccurate.
  4. On the Panthers' first drive of the second half, Cam Newton completed a 45-yard pass to Ted Ginn Jr. —— 有依据，段落 [1]；Passage 1 says Newton completed a 45-yard pass to Ginn on the Panthers' opening drive of the second half.

## 这个检查的局限

- 扰动是模型造出来的“干净”错误：一处改动、而且是故意让它和段落不一致。真实答案的错误更隐蔽（过度概括、把两段话拼错、推理多走了一步），检出率在真实错误上大概率更低。
- 原始答案被假定为忠实，但它们也是模型写的，可能本来就有无依据的内容；所以“误报”里有一部分可能是真错。judge-manual-check.md 留了 20 个原始答案给人工核对。
- 生成、扰动、裁判都是 Claude 家族的模型，可能有相同的盲点（同一家族给自己打分）。
- 扰动后没有逐条人工确认注入的事实确实无依据；如果 Haiku 改出来的内容碰巧段落里有，会被算成漏检。
