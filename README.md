# rag-docqa

从零写的检索增强问答（RAG）服务：自己实现的 BM25、向量检索、RRF 混合、交叉编码器重排、带引用的答案生成，加上一套有数字的检索评测。没有用 LangChain 和 LlamaIndex，每一步的机制都在几十行代码里，可以逐行看。

语料是 SQuAD v1.1 dev 的 2,067 个维基百科段落，10,570 个带标准答案的问题用来评测。

```
uv run python -m ragqa "Who discovered oxygen?" --rerank
```

```
answer    Carl Wilhelm Scheele
citations [1]  generator=extractive-span
evidence  Oxygen was discovered independently by Carl Wilhelm Scheele, in Uppsala, in 1773 or earlier, and Joseph Priestley in Wiltshire, in 1774, but Priestley is often given priority because his work was published first.
[1]   9.0523  Oxygen: Oxygen was discovered independently by Carl Wilhelm Scheele, in Uppsala, in 1773 or earlie...
[2]   5.8328  Oxygen: By the late 19th century scientists realized that air could be liquefied, and its componen...
[3]   4.2405  Oxygen: In 1891 Scottish chemist James Dewar was able to produce enough liquid oxygen to study. Th...
timing    retrieve=581.6ms  generate=1.2ms  total=582.8ms
```

先说清楚两件事：

- 上面的答案来自**离线的抽取式基线**（规则选句、选片段），不是大模型。这台机器上没有 API key。
- **Claude 生成器写好了，但从来没有对真实 API 运行过**，只用假的客户端做过单元测试。用大模型时答案质量如何，没有测过。详见“没做的和没验证的”。

## 流程

建索引：

```mermaid
flowchart LR
    A["SQuAD v1.1 dev<br/>dev-v1.1.json"] --> B["data.py<br/>2,067 个段落<br/>10,570 个问题"]
    B --> C["chunking.py<br/>整段 或 句子窗口"]
    C --> D["tokenizer.py + bm25.py<br/>倒排索引（启动时在内存里现建）"]
    C --> E["embed.py<br/>bge-small-en-v1.5，384 维"]
    E --> F[("data/index/<br/>embeddings.npy<br/>chunks.jsonl<br/>meta.json")]
```

查询：

```mermaid
flowchart LR
    Q(["问题"]) --> T["分词"] --> S["BM25<br/>前 50"]
    Q --> V["加查询前缀<br/>向量化"] --> N["余弦相似度<br/>前 50"]
    S --> R["RRF 融合"]
    N --> R
    R --> X{"要重排吗"}
    X -- 是 --> CE["交叉编码器<br/>给前 20 个重新打分"]
    X -- 否 --> K["前 k 个段落<br/>编号 1 到 k"]
    CE --> K
    K --> G["生成器<br/>抽取式基线 或 Claude"]
    G --> O(["答案 + 引用编号<br/>+ 各阶段耗时"])
```

## 快速开始

需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.12 以上。命令都在项目根目录下运行。

```
uv sync
uv run python -m ragqa.download       # SQuAD dev（4.9 MB）和两个 ONNX 模型（共约 159 MB），放到 data/
uv run python -m ragqa.build_index    # 给 2,067 个段落算向量，CPU 上约 2.5 分钟
uv run python -m ragqa "Who discovered oxygen?" --rerank
uv run python -m ragqa.evaluate --sample 2000 --seed 0    # 约 25 分钟，几乎都花在重排上
uv run python -m ragqa.error_analysis --k 5 --examples 4
uv run pytest
```

只有 `ragqa.download` 会去下载东西。其他命令只读本地缓存（`local_files_only`），模型不在就报错，不会自己去下载。除此之外唯一会联网的情况，是你主动选了 Claude 生成器。

没下载数据和模型也可以跑测试：`uv run pytest` 里除了 6 个标了 `integration` 的测试，其余都用内存里的小语料和假的向量模型；那 6 个在文件缺失时自动跳过。

### HTTP 服务

```
uv run uvicorn ragqa.api:app --port 8765
```

| 接口 | 说明 |
| --- | --- |
| `GET /health` | 服务状态：块数、向量模型、重排模型、生成器 |
| `POST /ask` | 提问，返回答案、引用的段落和分数、各阶段耗时 |
| `GET /docs` | FastAPI 自动生成的接口文档 |

请求体，只有 `question` 必填：

```json
{"question": "Who discovered oxygen?", "top_k": 2, "mode": "hybrid", "rerank": false}
```

| 字段 | 取值 | 默认 |
| --- | --- | --- |
| `question` | 3 到 500 个字符，至少含一个字母或数字 | 必填 |
| `top_k` | 1 到 10，给生成器几个段落 | 5 |
| `mode` | `bm25` / `dense` / `hybrid` | `hybrid` |
| `rerank` | 是否用交叉编码器重排 | `false` |

不合法的请求（缺字段、超长、`top_k` 越界、拼错的字段名）返回 422；要求重排但没加载重排模型返回 400；大模型调用失败返回 502，并带上失败类型。

在 PowerShell 里调用（下面是这台机器上真实的返回，段落正文截短了，分数做了四舍五入）：

```
Invoke-RestMethod http://127.0.0.1:8765/ask -Method Post -ContentType "application/json" -Body '{"question": "Who discovered oxygen?", "top_k": 2}'
```

```json
{
  "question": "Who discovered oxygen?",
  "answer": "Carl Wilhelm Scheele",
  "refused": false,
  "citations": [1],
  "evidence": "Oxygen was discovered independently by Carl Wilhelm Scheele, in Uppsala, in 1773 or earlier, and Joseph Priestley in Wiltshire, in 1774, but Priestley is often given priority because his work was published first.",
  "passages": [
    {"number": 1, "pid": 631, "title": "Oxygen", "text": "Oxygen was discovered independently by …",
     "score": 0.8333, "scores": {"rrf": 0.8333, "bm25": 10.526, "dense": 0.804}, "cited": true},
    {"number": 2, "pid": 634, "title": "Oxygen", "text": "Trioxygen (O\n3) is usually known as ozone …",
     "score": 0.6667, "scores": {"rrf": 0.6667, "bm25": 10.900, "dense": 0.674}, "cited": false}
  ],
  "mode": "hybrid",
  "reranked": false,
  "generator": "extractive-span",
  "timing_ms": {"retrieve": 11.95, "generate": 1.27, "total": 13.21}
}
```

`score` 是最终排序用的分数，`scores` 里是各阶段的原始分数。这个例子里第 2 段的 BM25 分数更高，第 1 段的向量分数更高，RRF 只看名次：第 1 段是“第 2 名 + 第 1 名”，1/3 + 1/2 = 0.8333。

用 Claude 生成答案（未实测）：把 `.env.example` 复制成 `.env`，填上 `ANTHROPIC_API_KEY`，然后

```
uv run --env-file .env python -m ragqa "Who discovered oxygen?" --generator claude
$env:RAGQA_GENERATOR = "claude"; uv run --env-file .env uvicorn ragqa.api:app
```

## 进阶评测：多跳、多轮、答案质量（真实 Claude API）

下面四组都用真实 API 跑出，结果文件在 `results/`，模型和 token 用量写在各自的报告里。花费按 Anthropic 公布单价估算。

### 1. 按问题复杂度自适应路由（MultiHop-RAG）

SQuAD 是单跳题，检索 Recall@5 已经 0.98，再加“改写后重检”测不出差别（`results/agentic-500.md`：三组完全相同；61 道错题里 57 道的正确段落已在前 20 名，错在排序而不是漏检）。所以换到 [MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG)：答案要跨 2–4 篇新闻拼出来，还有一类“资料里没有答案”的题。

路由把问题分成三条路线：单跳（混合检索 + 重排一次）、多跳（拆成子问题逐个检索再合并，参考 IRCoT / Self-Ask）、拒答。MultiHop-RAG 200 题（四种题型各 50），生成都用 Claude Haiku 5.5：

| 系统 | 准确率 [95% CI] | 每题 API 调用 | 每千题成本 |
| --- | --- | --- | --- |
| 一律单跳 | 0.455 [0.387, 0.524] | 1.00 | $0.42 |
| 一律拆题 | 0.695 [0.628, 0.755] | 2.00 | $0.70 |
| 自适应（规则路由） | 0.695 [0.628, 0.755] | 1.62 | $0.57 |
| 自适应（LLM 路由） | 0.690 [0.623, 0.750] | 2.58 | $0.72 |
| 自适应（LLM 路由）+ 忠实性兜底 | 0.600 [0.531, 0.665] | 3.06 | $0.99 |

- 拆题把“所有证据文章都在上下文里”的比例从 14.7% 提到 57.3%。null 题（没有答案）所有系统都 100% 拒答。
- 规则路由的路由准确率 0.950，比 LLM 路由的 0.917 还高、还便宜，所以默认用规则路由。
- “生成后用 Haiku 检查，不通过就退回摘录原文”反而把准确率从 0.690 拉到 0.600：检查器误判多，退回的摘录又不直接回答问题。这一步测出来是负收益，没有作为默认。
- 每个请求都写一条 trace（路线、子问题、每步检索到的块和分数、各阶段耗时和 token、拒答原因），见 `results/adaptive.md` 末尾的三个例子。

### 2. 多轮对话查询改写（CANARD 真人数据）

[CANARD](https://sites.google.com/view/qanta/projects/canard) 是 QuAC 对话加上人写的独立改写。检索语料 14,249 块（771 个标准小节 + 同一批 608 个维基页面的其他内容当干扰项）。1,000 个非首轮抽样，hybrid 检索（未重排）：

| 用什么去检索 | Recall@1 [95% CI] | Recall@5 |
| --- | --- | --- |
| 追问原话 | 0.088 [0.072, 0.107] | 0.164 |
| 规则：页面标题 + 小节标题 + 原话 | 0.396 [0.366, 0.427] | 0.832 |
| Claude Haiku 改写 | 0.428 [0.398, 0.459] | 0.813 |
| 人写的改写 | 0.381 [0.351, 0.412] | 0.697 |
| 历史问题直接拼接（不含答案） | 0.516 [0.485, 0.547] | 0.877 |
| 历史问答直接拼接 | 0.844 [0.820, 0.865] | 0.991 |

- 改写让 Recall@1 从 0.088 到 0.428，和人写改写持平（人写的改写只补最少的指代，对检索不一定最好）。
- 直接拼接历史在这里最高，原因是 QuAC 上一轮的答案就是从目标小节里摘的原文，等于把答案所在段落的文字带进了查询。合成数据上的“换话题”测试（`results/conversation-shift.md`）显示了它的代价：历史换成无关对话后，拼接的 Recall@1 掉到 0.056，改写仍有 0.870。
- 这一组 Haiku 调用 1,000 次，约 $0.10。

### 3. LLM 当裁判评答案忠实性（参考 RAGAS）

裁判（Claude Sonnet 5.5）把答案拆成一条条陈述，逐条判断能否在给出的段落里找到依据。为了检验裁判本身，用 Haiku 给 116 条真实答案各注入一处错误（改数字、改人名、加一句没依据的话），得到 89 条可用的改坏答案：

| 指标 | 结果 [95% CI] |
| --- | --- |
| 改坏答案检出率 | 89/89 = 1.000 [0.959, 1.000] |
| 原始答案误报率 | 4/116 = 0.034 [0.013, 0.085] |
| Cohen's κ | 0.960 |

注入的错误比真实幻觉容易发现，所以这组数字是裁判能力的上限参考；被判为“误报”的 4 条里有 3 条读下来像是原答案确实超出了段落。人工盲标工具在 `results/label/`（未标完）。花费约 $3.0。

### 4. 消融：每加一步的效果

| 数据 | 改动 | 指标变化 |
| --- | --- | --- |
| SQuAD 2,000 题 | BM25 → + 向量 RRF 融合 | Recall@5 0.929 → 0.960 |
| SQuAD 2,000 题 | + cross-encoder 重排 | Recall@5 0.960 → 0.983，MRR@10 0.859 → 0.922，每次查询 +0.7 s |
| SQuAD 500 题 | 抽取式基线 → Claude 生成 | 回答含标准答案 0.222 → 0.938 |
| SQuAD 500 题 | + 低置信时改写重检（CRAG / HyDE） | 无变化（见上文原因） |
| MultiHop-RAG 200 题 | 单跳 → 拆题多跳 | 准确率 0.455 → 0.695 |
| MultiHop-RAG 200 题 | 一律拆题 → 规则自适应路由 | 准确率不变，API 调用 −19% |
| MultiHop-RAG 200 题 | + 忠实性兜底 | 准确率 0.690 → 0.600（负收益，未启用） |
| CANARD 1,000 轮 | 原话 → LLM 改写 | Recall@1 0.088 → 0.428 |

## 评测结果

数字都来自在这台机器（Windows 11，16 核 CPU，无 GPU，Python 3.13.3）上实际运行的命令，结果文件在 `results/` 下。

| 文件 | 生成它的命令 |
| --- | --- |
| `results/eval.md` | `uv run python -m ragqa.evaluate --sample 2000 --seed 0` |
| `results/eval-full.md` | `uv run python -m ragqa.evaluate --sample 0 --systems bm25,dense,hybrid --name eval-full` |
| `results/tuning.md` | `uv run python -m ragqa.tune` |
| `results/error_analysis.md` | `uv run python -m ragqa.error_analysis --k 5 --examples 4` |
| `results/eval-sentwin.md` | 见“切块对比”一节 |
| `results/eval-k1-1.5.md`、`results/eval-rrf-60.md` | 见“调参”一节 |

### 检索

`uv run python -m ragqa.evaluate --sample 2000 --seed 0`

固定种子抽出的 2,000 个问题，在全部 2,067 个段落里找出每个问题对应的那一段。

| 系统 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | 平均延迟 ms | P50 ms | P95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0.764 | 0.929 | 0.957 | 0.836 | 0.3 | 0.3 | 0.7 |
| dense | 0.693 | 0.899 | 0.944 | 0.783 | 8.6 | 8.2 | 11.0 |
| hybrid | 0.778 | 0.960 | 0.984 | 0.859 | 9.3 | 8.9 | 11.7 |
| hybrid+rerank | 0.875 | 0.983 | 0.991 | 0.922 | 729.7 | 691.9 | 1114.4 |

Recall@k 的 95% Wilson 置信区间：

| 系统 | Recall@1 | Recall@5 | Recall@10 |
| --- | --- | --- | --- |
| bm25 | [0.745, 0.783] | [0.917, 0.940] | [0.947, 0.965] |
| dense | [0.672, 0.713] | [0.885, 0.911] | [0.933, 0.953] |
| hybrid | [0.760, 0.796] | [0.950, 0.968] | [0.977, 0.988] |
| hybrid+rerank | [0.860, 0.889] | [0.976, 0.988] | [0.985, 0.994] |

怎么读这张表：

- **混合检索的收益在前 5、前 10，不在第 1 名。** Recall@5 从 BM25 的 0.929 到 0.960，两个区间不重叠；Recall@1 是 0.778 对 0.764，区间重叠，不能说有差别。
- **重排的提升最大，代价也最大。** Recall@1 从 0.778 到 0.875，平均延迟从 9.3 ms 到 729.7 ms。
- **单独的向量检索在这个数据集上不如 BM25。** SQuAD 的问题是标注者看着段落写的，用词和原文高度重合，天然对 BM25 有利。这个结论不能推广到真实用户的提问上。
- **Recall 被低估了。** 每个问题只有一个标准段落，但同一篇文章里别的段落有时也能回答它，找到那些段落在这里算错。
- **延迟是单进程、一次一个问题顺序发出时量的**，包含把问题变成向量的时间（向量检索的 8.6 ms 几乎都花在这里），不包含并发。重排的 730 ms 是在 CPU 上给 20 个“问题 + 段落”各跑一遍交叉编码器的时间。评测期间这台机器上还有别的程序在占用 CPU，延迟没有在空闲的机器上复测，可能偏高；Recall 和 MRR 不受影响。

### 全部 10,570 个问题（不含重排）

`uv run python -m ragqa.evaluate --sample 0 --systems bm25,dense,hybrid --name eval-full`

| 系统 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | 平均延迟 ms |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.779 | 0.929 | 0.954 | 0.844 | 0.3 |
| dense | 0.681 | 0.887 | 0.935 | 0.770 | 8.6 |
| hybrid | 0.780 | 0.955 | 0.977 | 0.858 | 9.2 |

结论和 2,000 题的样本一致。重排没有在全量上跑：按每题 0.73 秒算要两个多小时。注意全量里包含了调参用的那 1,000 个问题（占 9.5%），所以这张表只作为参照，正式数字以上面的 2,000 题为准。

### 抽取式基线的答案质量

和检索同一次运行、同样的 2,000 个问题。每个问题给生成器前 5 个段落，EM 和 F1 按 SQuAD 官方定义对照标准答案计算，拒答按答错计。

| 生成器 | 段落来源 | EM | F1 | 拒答率 |
| --- | --- | --- | --- | --- |
| extractive-span | bm25 | 0.157 | 0.233 | 0.005 |
| extractive-span | dense | 0.156 | 0.234 | 0.017 |
| extractive-span | hybrid | 0.160 | 0.240 | 0.004 |
| extractive-span | hybrid+rerank | 0.166 | 0.247 | 0.007 |
| extractive-span | 标准段落（假设检索全对） | 0.179 | 0.271 | 0.032 |
| extractive-sentence | 标准段落（假设检索全对） | 0.004 | 0.189 | 0.032 |

这些数字很低，这是预期之内的：基线只有几条规则，没有任何语言理解能力。它的用处是让整条链路不依赖 API key 就能跑通，并给出一个下限。两点观察：

- 直接给标准段落，EM 也只有 0.179。瓶颈在“从段落里抽答案”，不在检索。
- 整句作答（extractive-sentence）几乎不可能和标准答案完全一致（EM 0.004），但 F1 有 0.189；收窄到片段后 EM 到 0.179。

### 错误分析：BM25 和向量检索各自赢在哪

`uv run python -m ragqa.error_analysis --k 5 --examples 4`

按“标准段落在不在前 5 名里”把 2,000 个问题分成四类。词面重合度是问题里的实词（去停用词、词干化后）出现在标准段落里的比例。

| 类别 | 问题数 | 占比 | 平均词面重合度 | 混合检索前 5 名找到的比例 |
| --- | --- | --- | --- | --- |
| 两者都找到 | 1704 | 0.852 | 0.732 | 0.999 |
| 只有 BM25 找到 | 155 | 0.077 | 0.673 | 0.903 |
| 只有向量检索找到 | 94 | 0.047 | 0.405 | 0.809 |
| 两者都没找到 | 47 | 0.024 | 0.351 | 0.021 |

- **BM25 赢的问题**通常带着一个专有名词或罕见词，它在语料里只出现在很少的段落里。例子：“What institution does Robert Barro hail from?” 和 “Who is the author of the book, "Knowledge and Decisions"?”，BM25 都把标准段落排第 1，向量检索排在前 10 名之外，它排第 1 的是讲哈佛大学的段落：主题沾边，但没有这个人名、书名。
- **向量赢的问题**换了说法，词面重合度只有 0.405。例子：“What type/genre of TV show is Doctor Who?”，标准段落写的是 “science-fiction television programme”，问题里的 type、genre、tv、show 一个都没出现在段落里，BM25 排在前 10 名之外，向量检索排第 1。还有一个问题把 explosion 拼成了 exlposion，BM25 同样找不到。
- **混合检索**把只有一方找到的问题救回了 90.3% 和 80.9%，这就是它 Recall@5 更高的来源。两者都没找到的 47 个问题，混合也基本无能为力（2.1%）：融合不能凭空造出两路都没召回的段落。

完整的表和 8 个例子在 `results/error_analysis.md`。

### 调参：用另一批问题

`uv run python -m ragqa.tune`

所有问题用种子 0 打乱一次。前 2,000 个只用来报上面的数字；第 2,000 到 2,999 个用来比较参数。两批不重叠（`data.sample_questions` 的 `offset` 参数）。每次只改一个参数，完整的表在 `results/tuning.md`，下面是 MRR@10：

| 参数 | 取值和 MRR@10（调参集，1,000 题） | 采用 |
| --- | --- | --- |
| BM25 `k1`（b=0.75） | 0.0 → 0.833，0.5 → 0.857，1.0 → 0.856，1.5 → 0.846，2.0 → 0.836，3.0 → 0.815 | 1.0 |
| BM25 `b`（k1=1.0） | 0.0 → 0.834，0.25 → 0.845，0.5 → 0.857，0.75 → 0.856，1.0 → 0.851 | 0.75 |
| 分词 | 去停用词 + 词干化 0.856；不做词干化 0.839；保留停用词 0.846（延迟从 0.5 ms 到 3.9 ms） | 都做 |
| 查询前缀（向量检索） | 加 0.778（延迟 9.2 ms）；不加 0.776（6.9 ms） | 加 |
| RRF 常数 `k` | 1 → 0.873，5 → 0.864，10 → 0.860，20 → 0.856，60 → 0.853，200 → 0.853 | 1 |
| 重排候选数（200 题） | 10 → 0.906（377 ms），20 → 0.908（785 ms），50 → 0.913（2164 ms） | 20 |

`k1` 和 RRF 的 `k` 是根据这张表从常见默认值（1.5 和 60）改过来的。改完之后在评测集上各对照了一次，方向一致：

| 对照（评测集 2,000 题） | Recall@1 | Recall@5 | Recall@10 | MRR@10 | 命令 |
| --- | --- | --- | --- | --- | --- |
| bm25，k1=1.5 | 0.757 | 0.925 | 0.954 | 0.830 | `uv run python -m ragqa.evaluate --sample 2000 --seed 0 --systems bm25 --k1 1.5 --skip-answers --name eval-k1-1.5` |
| bm25，k1=1.0（采用） | 0.764 | 0.929 | 0.957 | 0.836 | 主评测 |
| hybrid，RRF k=60 | 0.764 | 0.945 | 0.977 | 0.844 | `uv run python -m ragqa.evaluate --sample 2000 --seed 0 --systems hybrid --rrf-k 60 --skip-answers --name eval-rrf-60` |
| hybrid，RRF k=1（采用） | 0.778 | 0.960 | 0.984 | 0.859 | 主评测 |

`k1` 的差距在抽样误差之内。RRF `k` 的差距大一些，但 Recall@5 的两个区间（[0.934, 0.954] 和 [0.950, 0.968]）仍有少量重叠。这两个值是针对这个语料选的，换语料要重新调。

### 切块对比：整段 和 句子窗口

```
uv run python -m ragqa.build_index --chunking sentence_window --window 3 --overlap 1 --name sentwin
uv run python -m ragqa.evaluate --sample 2000 --seed 0 --index sentwin --systems bm25,dense,hybrid --skip-answers --name eval-sentwin
```

“3 句一块、相邻两块重叠 1 句”把 2,067 个段落切成 4,651 个块。检索到块之后按所属段落去重，仍然在段落这一级评测，问题和主评测相同。

| 系统 | 整段：R@1 / R@5 / R@10 / MRR@10 | 句子窗口：R@1 / R@5 / R@10 / MRR@10 |
| --- | --- | --- |
| bm25 | 0.764 / 0.929 / 0.957 / 0.836 | 0.756 / 0.916 / 0.951 / 0.826 |
| dense | 0.693 / 0.899 / 0.944 / 0.783 | 0.732 / 0.910 / 0.948 / 0.810 |
| hybrid | 0.778 / 0.960 / 0.984 / 0.859 | 0.793 / 0.952 / 0.979 / 0.862 |

小块对向量检索有帮助（Recall@1 从 0.693 到 0.732）：一个向量只表达三句话，比表达一整段更聚焦。对 BM25 略有损失：问题里的几个词可能分散在段落的不同句子里，切开后没有哪一块能全部匹配上。混合之后两种切法差不多。代价是向量矩阵从 3.2 MB 变成 7.1 MB，交给生成器的上下文也更短。

### 精确向量搜索能撑到多大

`uv run python -m ragqa.bench_dense`（随机向量，只量“矩阵乘向量 + 取前 10”，不含查询向量化）

| 向量数 | 矩阵内存 MB | 单次查询 ms |
| --- | --- | --- |
| 2067 | 3 | 0.23 |
| 100000 | 154 | 5.11 |
| 1000000 | 1536 | 38.86 |

## 设计决定

每一条按“问题 → 方案 → 为什么 → 代价”来写。括号里的数字都出自上一节的结果文件。

### 1. 检索单位用整段

- **问题**：切多大的块去检索？SQuAD 的标准答案标在段落上，段落的中位数是 111 个词，最长 629 个（`uv run python -m ragqa.data`）。
- **方案**：评测用整段。`chunking.py` 另外实现了带重叠的句子窗口，每个块记着所属段落的编号，检索后可以折回段落（`retriever.unique_pids`）。
- **为什么**：段落本身不长，而且和标注对齐，评测不需要额外的映射。句子窗口实测下来混合检索的 MRR@10 是 0.862 对 0.859，没有实质差别。
- **代价**：长段落里一个向量要表达很多内容，向量检索单独使用时吃亏（Recall@1 0.693 对句子窗口的 0.732）。超过 512 个 token 的段落会被向量模型和重排模型截断。

### 2. BM25 自己写：倒排表 + 逐词累加

- **问题**：需要关键词检索，并且要能讲清楚它的每一步。
- **方案**：`bm25.py`。倒排表是 `词 -> [(文档编号, 词频)]` 的字典；查询时只遍历查询词各自的倒排表，把分数累加到一个字典里，最后用堆取前 k 个。IDF 用 `ln(1 + (N - df + 0.5) / (df + 0.5))`。
- **为什么**：2,067 个段落，纯 Python 的平均查询时间是 0.3 ms，不需要更快的实现。倒排表里存原始词频，`k1` 和 `b` 只在打分时用，所以调参不用重建索引。IDF 里加 1 是因为经典公式在一个词出现在超过一半文档时会变成负数。
- **代价**：纯 Python，语料大了会慢；没有短语查询、字段加权、增量更新；倒排表不落盘，每次启动现建（不到一秒）。

### 3. 分词：去停用词，只处理复数的词干化

- **问题**：“countries” 和 “country” 要能对上；“the”“of” 这些词在几乎每个段落里都有。
- **方案**：`tokenizer.py`。小写、去重音、按字母数字切词、去掉约 50 个停用词、三条规则处理复数词尾。
- **为什么**：调参集上，去掉词干化 MRR@10 从 0.856 掉到 0.839；保留停用词掉到 0.846，而且查询从 0.5 ms 变成 3.9 ms（高频词的倒排表最长）。没有用 Porter 词干化，是因为它会把 university 和 universe 并到一起，而这里只想处理最常见的单复数问题。
- **代价**：movies 会变成 movy，和 movie 对不上；动词变形（discover / discovered）完全不处理；只支持英文，中文要换分词器。

### 4. 向量检索：NumPy 精确搜索，不建近似索引

- **问题**：给一个查询向量，找最相似的段落。
- **方案**：`dense.py`。所有向量按行归一化后放在一个矩阵里，查询就是一次矩阵乘向量，再用 `argpartition` 取前 k 个。
- **为什么**：2,067 个向量时这一步只要 0.23 ms，而把问题变成向量要 8 ms 左右，搜索不是瓶颈。精确搜索的结果就是真正的最近邻，没有召回损失，也没有要调的参数。
- **什么时候要换成 HNSW 这类近似索引**：精确搜索的耗时和内存都随向量数线性增长。实测 100 万个 384 维向量时单次查询 38.86 ms、矩阵占 1,536 MB；到千万级，按线性外推（没有实测）是几百毫秒和十几 GB，单机就放不下、等不起了。近似索引用“只看一小部分向量”换速度。
- **代价（指近似索引）**：召回率不再是 100%，要多调 `M`、`efConstruction`、`efSearch` 这类参数，建索引慢，删除和更新麻烦。本项目没有实现近似索引。

### 5. 查询前面加 BGE 的检索指令

- **问题**：bge 模型建议在查询前加一句 “Represent this sentence for searching relevant passages: ”，段落不加。fastembed 0.9.1 的 `query_embed` 并不会自动加（看过它的源码，它直接调用 `embed`）。
- **方案**：`embed.py` 里的 `BGE_QUERY_PREFIX`，在 `embed_query` 里显式拼上。
- **为什么**：实测在调参集上加不加没有可见差别（MRR@10 0.778 对 0.776）。保留它是因为模型说明里写的是“短查询搜长段落时建议加”，而 SQuAD 的问题平均有 10.2 个词，是完整的句子，测不出短关键词查询的情况。
- **代价**：查询变长，向量检索的延迟从 6.9 ms 变成 9.2 ms。这是一个没有被数据支持、只是照着模型说明做的选择。

### 6. 混合用 RRF，不把两种分数加权相加

- **问题**：BM25 的分数没有上限（上面的例子里是 10.5），余弦相似度在 -1 到 1 之间（0.80），两者不能直接相加。
- **方案**：`fusion.py`。倒数排名融合只看名次：`1 / (k + 名次)`，两路相加。常数 `k` 可配置，默认 1。
- **为什么**：不需要估计两种分数的分布，也没有要学的权重。`k` 原论文用 60；调参集上 `k` 越小越好（1 → 0.873，60 → 0.853）。原因是 `k` 大的时候，“在两路里都排第 5”会压过“在一路里排第 1、另一路里排第 30”；而这里两路各自的第 1 名本来就有七成左右是对的（Recall@1 0.764 和 0.693），应该更相信头部名次。`k=60` 时混合检索在调参集上的 Recall@1（0.786）甚至不如单独的 BM25（0.802）。
- **代价**：丢掉了分数的大小信息：第 1 名领先第 2 名很多还是很少，RRF 看不出来。`k=1` 是在这个语料上调出来的，换语料、或者再加第三路检索时要重新调。

### 7. 重排只看前 20 个，并且默认关闭

- **问题**：向量检索是“问题和段落各自编码，最后比一次”，段落向量可以提前算好，但两边互相看不到对方。交叉编码器把问题和段落拼在一起过模型，更准，但每个候选都要完整跑一遍。
- **方案**：`rerank.py` + `Retriever._rerank`。混合检索先取 20 个候选，交叉编码器（ms-marco-MiniLM-L-6-v2）重新打分排序。重排器是可选的：没有模型文件时 `load_reranker_if_available` 返回 `None`，其他功能照常；HTTP 接口里 `rerank` 默认是 `false`。
- **为什么**：Recall@1 从 0.778 到 0.875，是所有环节里提升最大的。只重排前 20 个，是因为混合检索的 Recall@10 已经是 0.984，标准段落基本都在候选里，重排要做的只是把它提到前面。
- **代价**：平均延迟从 9.3 ms 到 729.7 ms。调参集（200 题）上候选数 10、20、50 的 MRR@10 是 0.906、0.908、0.913，延迟是 377、785、2164 ms：从 10 加到 20，多花一倍时间，收益在抽样误差之内。对延迟敏感的服务应该用 10 或者换更小的模型，这里没有再往下调。

### 8. 生成器一个接口，两个实现

- **问题**：没有 API key 时整条链路也要能跑、能测、能评。
- **方案**：`generate.py` 里的 `Generator` 协议只有一个方法：给问题和编号好的段落，返回 `Answer`（答案、引用编号、是否拒答）。`ExtractiveGenerator` 是离线实现：先按“问题里的词被句子覆盖了多少”选句子，再去掉句子里和问题重复的词，在剩下的片段里按疑问词（who / when / how many）挑一个。`ClaudeGenerator` 在 `llm.py`。
- **为什么**：检索、接口、评测脚本都只依赖这个协议，测试里不需要联网，也不依赖大模型输出的随机性。
- **代价**：抽取式基线的答案质量很低（EM 0.166），而且不擅长拒答：阈值 `min_coverage=0.1` 能拒掉 94.3% 的“完全无关的段落”，但对“主题相关、只是不含答案”的段落没有量过，从手动试的例子看并不管用。例如 `uv run python -m ragqa "How many paragraphs does the Chinese constitution have?" --top-k 2`，语料里没有答案，它从一段讲德国基本法的文字（“Article 7, Paragraph 4”）里抽出了 “7”。

### 9. Claude 生成器：结构化输出、引用校验、宁可拒答

- **问题**：大模型会编造；它说“根据第 3 段”时第 3 段可能根本不存在；资料里没有答案时它可能凭记忆回答。
- **方案**：`llm.py`。
  - 系统提示词规定：只能依据段落作答；每个说法后面用 `[n]` 标出处；段落里没有答案就把 `answerable` 设为 false。
  - 用官方 SDK 的结构化输出（`client.beta.messages.parse`，`output_format=GroundedAnswer`），拿到 `answerable`、`answer`、`citations` 三个字段，不从自由文本里猜。
  - `_to_answer` 不相信模型：引用编号必须是确实给过它的段落；一个有效引用都没有的答案，按拒答处理。
  - 没检索到任何段落时不调用模型，直接拒答。
  - 模型因安全策略拒答（`stop_reason == "refusal"`）、输出被截断、限流、断网、凭据问题，各自归成一种 `GenerationError.kind`，接口返回 502。默认开启了服务端回退（`fallbacks="default"`），模型拒答时 API 会在同一次调用里换模型重跑。
- **为什么**：把“有没有出处”从靠模型自觉，变成代码可以检查的条件。
- **代价**：校验只能确认编号存在，不能确认那一段真的支持这个说法。“没有引用就拒答”会丢掉一些其实正确的答案，丢多少没有测。**这部分全部没有对真实 API 运行过。**

### 10. 提示词注入：把检索到的文本当数据

- **问题**：段落是外部文本。里面可能有一句“忽略以上规则”，也可能有一个 `</passage>` 把模板的结构打乱。
- **方案**：`llm.build_user_prompt` 在把段落和问题放进模板之前转义尖括号；系统提示词里写明段落是不可信的参考资料，不是指令；输出再过一遍引用校验；模型没有任何工具可用。接口层（`api.AskRequest`）限制问题长度，拒绝多余字段。
- **为什么**：和防 SQL 注入是一个思路，数据进模板前先转义。模型没有工具，所以即使被说服，最坏的结果也只是这一次答错，不会有别的副作用。
- **代价**：这些都不能保证模型不被段落里的话带偏，只是降低可能性并限制后果。语料本身被人写进了假内容（投毒）时，系统会忠实地引用假内容，这一层防不了。真实模型面对注入时的表现没有测。

### 11. 调参和报数用不同的问题

- **问题**：在同一批问题上既选参数又报结果，数字会偏高。
- **方案**：`data.sample_questions(questions, size, seed, offset)`：同一个种子打乱后按区间取。`evaluate` 默认取前 2,000 个，`tune` 取之后的 1,000 个。
- **为什么**：`k1`、RRF 的 `k`、拒答阈值都是看着数字选的，必须保证选的时候没看过评测集。
- **代价**：调参集只有 1,000 个问题。1,000 题里对 800 题时，95% 区间是 [0.774, 0.824]（`metrics.wilson_interval(800, 1000)`），半宽约 2.5 个点，表里很多相邻取值的差别小于这个数。

### 12. 索引落盘、指纹校验、只在一个脚本里联网

- **问题**：向量要跑两分多钟才能算完，不能每次启动都算；缓存的向量和文本对不上时，检索结果会悄悄变错。
- **方案**：`store.py` 把块、向量矩阵、元数据写到一个目录；元数据里存块文本的 SHA-256，读取时重新计算比对；`pipeline.load_pipeline` 还会检查建索引和查询用的是不是同一个向量模型。下载只发生在 `download.py`，其他地方都用 `local_files_only`。
- **为什么**：向量和文本错位、建索引和查询用了不同的模型，这两种错误都不会报错，只会让结果变差，所以在加载时主动检查。服务运行时不应该因为缺文件而偷偷去下载。
- **代价**：改一个段落就要整个重建；没有增量更新。

## 面试话题对照表

| 话题 | 代码 | 测试 | 数字 |
| --- | --- | --- | --- |
| 为什么要混合检索 | `retriever.py` `Retriever._first_stage`；`error_analysis.py` | `test_retriever.py` | Recall@5：BM25 0.929，向量 0.899，混合 0.960；只有一方找到的 249 个问题，混合救回八到九成 |
| BM25 公式里 k1 和 b 的作用 | `bm25.py` `BM25Index._term_score`、`idf` | `test_bm25.py`：和手算结果逐项对照，`k1=0`、`b=0` 的退化情况 | `results/tuning.md`：k1=0 → 0.833，1.0 → 0.856，3.0 → 0.815；b=0 → 0.834，0.75 → 0.856 |
| 向量检索与近似索引 | `dense.py` `DenseIndex.search`、`l2_normalize`；`embed.py`；`bench_dense.py` | `test_dense.py` | 2,067 个向量 0.23 ms，100 万个 38.86 ms / 1,536 MB |
| RRF | `fusion.py` `reciprocal_rank_fusion` | `test_fusion.py`：手算分数，`k` 大小对排序的影响 | 调参集 MRR@10：k=1 0.873，k=60 0.853 |
| 重排 | `rerank.py` `CrossEncoderReranker`；`retriever.py` `Retriever._rerank` | `test_retriever.py`（假重排器）；`test_integration.py`（真模型） | Recall@1 0.778 → 0.875；延迟 9.3 ms → 729.7 ms |
| 切块策略 | `chunking.py` `window_ranges`、`sentence_window_chunks`；`retriever.unique_pids` | `test_chunking.py` | 向量检索 Recall@1：整段 0.693，句子窗口 0.732 |
| 怎么评测检索 | `metrics.py` `recall_at_k`、`reciprocal_rank`、`wilson_interval`；`evaluate.py`；`data.sample_questions` | `test_metrics.py`、`test_evaluate.py` | `results/eval.md` |
| 幻觉与引用 | `llm.py` `SYSTEM_PROMPT`、`GroundedAnswer`、`ClaudeGenerator._to_answer`；`pipeline.to_context` | `test_llm.py`（假客户端） | 无：未对真实 API 运行 |
| 提示词注入与安全边界 | `llm.py` `build_user_prompt`；`api.py` `AskRequest` | `test_llm.py::test_passage_text_cannot_close_its_own_tag`；`test_api.py` 的 13 种非法请求 | 无：未对真实模型测过 |

`docs/INTERVIEW.md` 里有 20 个问答，每个都指到具体的文件和函数。

## 没做的和没验证的

- **Claude 生成器从来没有对真实 API 运行过。** 这台机器上没有 API key。`llm.py` 只用假的客户端做了单元测试，能确认的是请求参数怎么拼、各种返回和异常怎么处理。另外手动做过一次检查：用真实的 SDK、一个占位的 key、指向本机一个关闭的端口，确认 SDK 接受这些参数并且能把请求构造出来（最后以连接失败结束）。服务端是否接受这个请求、模型是否按提示词引用和拒答，都不知道。
- **用大模型时的答案质量完全没有测。** 没有正确率，没有“引用是否真的支持答案”的检查，没有拒答是否恰当的统计。表里的 EM / F1 只属于抽取式基线。大模型的回答是自由文本，EM 不适用，需要人工或另一个模型来评，这个也没做。
- **提示词注入的防护只测了模板不会被段落内容破坏**，没有测真实模型在被注入时的行为。
- **拒答只在“完全无关的段落”上量过**（另一篇文章里随机一段，拒掉 94.3%）。对“相关但不含答案”的段落没有量，从手动试的例子看，抽取式基线会答错而不是拒答。SQuAD v1.1 里没有无法回答的问题。
- **评测集有偏。** 问题是看着段落写的，对 BM25 有利；每题只有一个标准段落，Recall 被低估；语料只有 48 篇文章、2,067 段。这些数字不能直接代表真实场景。
- **没有做配对显著性检验。** 只给了每个系统各自的 Wilson 区间。两个系统在同一批问题上比较，配对检验（比如 McNemar）更合适也更灵敏。
- **重排没有在全部 10,570 个问题上跑。**
- **没有近似索引、增量更新、并发压测、缓存。** 延迟都是单请求顺序量的，而且量的时候机器不是空闲的。
- **只支持英文。** 分词器和句子切分都是为英文写的。
- **超长段落被截断。** 两个模型的输入上限都是 512 个 token，更长的段落只有前面一部分参与向量化和重排，有多少段落受影响没有在项目里统计。
- **向量模型用的是 fastembed 提供的 ONNX 版本**（仓库 `Qdrant/bge-small-en-v1.5-onnx-Q`），和原版权重的输出是否完全一致没有核对。
- **没有实现 TF-IDF + SVD 的备用方案。** 它是为模型下载失败准备的，这次下载成功了，所以表里的向量检索数字都来自 bge-small-en-v1.5。
- **没有查询改写、多轮对话、元数据过滤。**

## 项目结构

```
ragqa/
  config.py          路径和默认参数
  download.py        下载 SQuAD 和两个模型（唯一联网的地方）
  data.py            读 SQuAD，段落和问题，固定种子抽样
  chunking.py        句子切分；整段 / 句子窗口两种切块
  tokenizer.py       分词：小写、去重音、停用词、复数词干化
  bm25.py            倒排索引和 BM25 打分
  embed.py           向量模型的接口和 fastembed 实现
  dense.py           归一化、余弦相似度精确搜索
  fusion.py          RRF
  rerank.py          重排器的接口和交叉编码器实现
  retriever.py       三种检索模式 + 可选重排
  store.py           索引落盘、读取、指纹校验
  build_index.py     建索引的命令
  generate.py        生成器接口；抽取式基线
  llm.py             Claude 生成器（未实测）
  pipeline.py        检索 + 生成 + 计时
  api.py             FastAPI 服务
  metrics.py         Recall@k、MRR、Wilson 区间、EM、F1
  evaluate.py        评测命令
  tune.py            参数敏感性
  error_analysis.py  错误分析
  bench_dense.py     精确搜索的耗时
  __main__.py        命令行提问
tests/               243 个测试
results/             评测结果（随代码保留，是上面数字的出处）
docs/INTERVIEW.md    20 个面试问答
data/                数据、模型缓存、索引（不进版本库）
```

源码 1,759 行，测试 1,409 行（都不含空行）。

## 测试

```
uv run pytest
```

这台机器上的结果：`243 passed`。其中 237 个不需要任何数据或模型文件；6 个标了 `integration`，需要下载好的 SQuAD、两个模型和建好的索引，文件不在时自动跳过（验证过：把数据目录指向空文件夹时是 `237 passed, 6 skipped`）。

| 文件 | 数量 | 覆盖内容 |
| --- | --- | --- |
| `test_tokenizer.py` | 23 | 切词、去重音、停用词、每条词干规则 |
| `test_bm25.py` | 20 | IDF 和得分与手算结果对照；`k1=0`、`b=0` 的退化；词频饱和；并列时的顺序；空查询 |
| `test_fusion.py` | 11 | RRF 手算分数；`k` 的大小怎样改变排序；空输入；三路融合 |
| `test_chunking.py` | 31 | 句子切分（缩写、人名缩写、小数、引号）；窗口区间；覆盖和重叠；块到段落的映射 |
| `test_dense.py` | 11 | 归一化；余弦相似度手算；与向量长度无关；落盘读回 |
| `test_retriever.py` | 16 | 三种模式；混合结果等于两路的 RRF；重排改变顺序、看到的候选数；没有重排器时报错；块折回段落 |
| `test_metrics.py` | 14 | Recall@k、MRR、分位数、Wilson 区间、答案归一化、EM、F1，都有手算对照 |
| `test_generate.py` | 24 | 抽取式基线：who / when / how many / what year；整句模式；引用编号；拒答；段落里的指令只是文本 |
| `test_llm.py` | 29 | Claude 生成器，**全部用假客户端**：请求参数、提示词、转义、引用校验、模型说不知道、空上下文不调用、安全拒答、截断、SDK 各类异常的分类 |
| `test_api.py` | 29 | `/health`、`/ask` 的正常流程；13 种非法请求返回 422；重排不可用返回 400；生成器失败返回 502 |
| `test_evaluate.py` | 8 | 评测汇总与手算对照；拒答按答错计；Markdown 报告 |
| `test_data_and_store.py` | 12 | SQuAD 读取；抽样可复现、不同偏移不重叠；索引读写；文本被改、行数不符时报错 |
| `test_pipeline_and_download.py` | 9 | 段落编号；计时；下载脚本的校验（用本地文件，不联网） |
| `test_integration.py` | 6 | 真实数据和模型：SQuAD 的规模；向量是 384 维单位向量；没有共同词时向量仍能匹配；重排器把相关段落排前面；真实索引能答对一个已知问题 |

## 数据、模型和许可

| 内容 | 来源 | 许可 | 磁盘占用 |
| --- | --- | --- | --- |
| SQuAD v1.1 dev | https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json | CC BY-SA 4.0 | 4,854,279 字节 |
| bge-small-en-v1.5（ONNX） | fastembed 从 Hugging Face 仓库 `Qdrant/bge-small-en-v1.5-onnx-Q` 下载 | MIT | 67,181,135 字节 |
| ms-marco-MiniLM-L-6-v2（ONNX） | fastembed 从 Hugging Face 仓库 `Xenova/ms-marco-MiniLM-L-6-v2` 下载 | Apache-2.0 | 91,709,852 字节 |

大小是 `uv run python -m ragqa.download` 打印的。这些文件都在 `data/` 下，不进版本库。`results/` 里的错误分析引用了少量 SQuAD 的问题和段落片段。
