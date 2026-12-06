# 多轮对话检索评测（合成数据）

命令：`uv run --env-file .env python -m ragqa.eval_conversation --topic-shift`

数据：data/conversations/squad_conv.jsonl，150 个对话，评测其中 216 个通过质量检查的追问。对话是用 Claude 把 SQuAD dev 的问题改写成追问造出来的，不是真人对话（见 docs/notes/conversation.md）。
检索：hybrid+rerank，语料 2067 个段落。改写模型 claude-haiku-5-5，effort low。

**换话题压力测试**：每个问题的历史换成另一个对话（另一个段落）的历史，当前问题是独立的 SQuAD 原题，所以 (a) 和 (d) 是同一句话。理想的改写器应该原样返回问题；这一组看的是历史“帮倒忙”时各方法掉多少。

| 查询 | Recall@1 | 95% CI | Recall@5 | 95% CI | MRR@10 | 相对 (a) 在 R@1 上 赢/输 |
| --- | --- | --- | --- | --- | --- | --- |
| (a) 只用追问原话 | 0.880 | [0.829, 0.917] | 0.968 | [0.935, 0.984] | 0.915 | — |
| (诊断) 只用历史、不看追问 | 0.000 | [0.000, 0.017] | 0.000 | [0.000, 0.017] | 0.000 | 0 / 190 |
| (b) 历史 + 追问直接拼接 | 0.056 | [0.032, 0.095] | 0.347 | [0.287, 0.413] | 0.187 | 0 / 178 |
| (c) Claude 改写 | 0.870 | [0.819, 0.909] | 0.954 | [0.917, 0.975] | 0.905 | 0 / 2 |
| (d) SQuAD 原题（上限） | 0.880 | [0.829, 0.917] | 0.968 | [0.935, 0.984] | 0.915 | 0 / 0 |

## 改写本身

- 调用 216 次，输入 157486 token，输出 6270 token（含思考）。按公布价格估算约 $0.0189。
- 失败退回原话：{}。
- 和 SQuAD 原题完全一致（归一化后）：0.884；按词 F1：0.980。

## 改写救回来的例子（原话第 1 名没命中，改写后命中）

（没有）


## 改写没救回来的例子（改写后前 5 名都没有，原题第 1 名命中）

- 历史：Q: New techniques of building construction are being researched, made possible by advances in what?  A: 3D printing technology / Q: In what amount of time is building printing making it possible to flexibly construct small commercial buildings and private habitations?  A: around 20 hours
  - 追问：What is the throat called?
  - Claude 改写：In the context of 3D printing building construction, what is the throat called?
  - SQuAD 原题：What is the throat called?
  - 标准段落的名次：raw 1，history >10，concat >10，rewrite 7，gold 1
