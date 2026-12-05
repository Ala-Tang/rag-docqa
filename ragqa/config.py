"""路径和默认参数集中放在这里，其他模块不再各自拼路径。

下载的数据、模型缓存、建好的索引都在 data/ 下面，这个目录整体被 .gitignore 忽略；
评测结果在 results/ 下面，体积小，随代码一起保留，作为 README 里数字的出处。
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 测试和临时实验可以用环境变量把数据目录指到别处，不动项目里的 data/。
DATA_DIR = Path(os.environ.get("RAGQA_DATA_DIR", str(PROJECT_ROOT / "data")))

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
SQUAD_PATH = DATA_DIR / "squad" / "dev-v1.1.json"
MODEL_CACHE_DIR = DATA_DIR / "models"
INDEX_DIR = DATA_DIR / "index"
RESULTS_DIR = PROJECT_ROOT / "results"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

# 下面两个默认值是在“调参用”的 1000 个问题上选的（uv run python -m ragqa.tune，
# 结果在 results/tuning.md），这批问题和报最终数字的问题不重叠。
# k1 常见的取值是 1.2 到 2.0；这个语料的段落短，k1 在 0.5 到 1.0 之间更好。b 用常见的 0.75。
BM25_K1 = 1.0
BM25_B = 0.75
# RRF 原论文（Cormack 等，2009）用 60。这里只有两路检索，而且各自的第一名都比较准，
# 小的常数（更看重头部名次）在调参集上 MRR 更高。
RRF_K = 1
# 混合检索时，每一路各取多少个候选去融合。
FUSION_DEPTH = 50
# 重排只看融合后的前多少个候选：越多越准，也越慢。
RERANK_DEPTH = 20
