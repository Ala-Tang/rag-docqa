# 多轮对话检索评测（合成数据）

命令：`uv run --env-file .env python -m ragqa.eval_conversation`

数据：data/conversations/squad_conv.jsonl，150 个对话，评测其中 216 个通过质量检查的追问。对话是用 Claude 把 SQuAD dev 的问题改写成追问造出来的，不是真人对话（见 docs/notes/conversation.md）。
检索：hybrid+rerank，语料 2067 个段落。改写模型 claude-haiku-5-5，effort low。

| 查询 | Recall@1 | 95% CI | Recall@5 | 95% CI | MRR@10 | 相对 (a) 在 R@1 上 赢/输 |
| --- | --- | --- | --- | --- | --- | --- |
| (a) 只用追问原话 | 0.722 | [0.659, 0.778] | 0.843 | [0.788, 0.885] | 0.776 | — |
| (诊断) 只用历史、不看追问 | 0.968 | [0.935, 0.984] | 1.000 | [0.983, 1.000] | 0.984 | 56 / 3 |
| (b) 历史 + 追问直接拼接 | 0.977 | [0.947, 0.990] | 1.000 | [0.983, 1.000] | 0.987 | 56 / 1 |
| (c) Claude 改写 | 0.926 | [0.883, 0.954] | 0.981 | [0.953, 0.993] | 0.948 | 48 / 4 |
| (d) SQuAD 原题（上限） | 0.880 | [0.829, 0.917] | 0.968 | [0.935, 0.984] | 0.915 | 39 / 5 |

注意“只用历史”这一行：这个合成集里每一轮都出自同一个段落，光拿历史去检索就能找到标准段落，所以 (b) 拼接和 (c) 改写的高分有一部分来自历史本身，不能当成真实多轮场景的效果。历史有误导时的表现见换话题压力测试（results/conversation-shift.md）。

## 改写本身

- 调用 216 次，输入 156834 token，输出 7501 token（含思考）。按公布价格估算约 $0.0194。
- 失败退回原话：{}。
- 和 SQuAD 原题完全一致（归一化后）：0.167；按词 F1：0.778。

## 改写救回来的例子（原话第 1 名没命中，改写后命中）

- 历史：Q: Who were otachi?  A: non-Mongol physicians
  - 追问：What type of medicine did they focus on?
  - Claude 改写：What type of medicine did otachi, the non-Mongol physicians, focus on?
  - SQuAD 原题：What type of medicine did otachi focus on?
  - 标准段落的名次：raw 10，history 1，concat 1，rewrite 1，gold 1
- 历史：Q: What campaign did the Communist regime initiate after WWII?  A: "Bricks for Warsaw"
  - 追问：What type of housing was erected in it as part of that process?
  - Claude 改写：What type of housing was erected in Warsaw as part of the post-WWII 'Bricks for Warsaw' campaign initiated by the Communist regime?
  - SQuAD 原题：What type of housing was erected in Warsaw as part of the Bricks for Warsaw process?
  - 标准段落的名次：raw 4，history 1，concat 1，rewrite 1，gold 1
- 历史：Q: What was Loudoun's plans for 1757?  A: attack on New France's capital, Quebec
  - 追问：What was the purpose of his troops at Fort Henry?
  - Claude 改写：What was the purpose of Loudoun's troops at Fort Henry?
  - SQuAD 原题：What was the purpose of Loudoun's troops at Fort Henry?
  - 标准段落的名次：raw 2，history 1，concat 1，rewrite 1，gold 1
- 历史：Q: What type of movement is the Muslim Brotherhood?  A: Islamist
  - 追问：How does its competence compare against what type of local governments?
  - Claude 改写：How does the Muslim Brotherhood's competence compare against what type of local governments?
  - SQuAD 原题：The Muslim Brotherhood's competence compares well against what type of local governments?
  - 标准段落的名次：raw 2，history 1，concat 1，rewrite 1，gold 1

## 改写没救回来的例子（改写后前 5 名都没有，原题第 1 名命中）

- 历史：Q: The inside of a ctenophore is lined with what?  A: epithelium / Q: What do those photocytes produce?  A: bioluminescence
  - 追问：What is its throat called?
  - Claude 改写：What is the throat of a ctenophore called?
  - SQuAD 原题：What is the throat called?
  - 标准段落的名次：raw 1，history 2，concat 2，rewrite >10，gold 1
