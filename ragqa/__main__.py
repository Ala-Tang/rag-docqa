"""命令行提问：

uv run python -m ragqa "Which NFL team won Super Bowl 50?" --rerank
"""

from __future__ import annotations

import argparse
import sys

from ragqa.pipeline import load_pipeline
from ragqa.retriever import MODES


def main() -> None:
    parser = argparse.ArgumentParser(prog="ragqa", description="Ask one question against the index.")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--generator", choices=["extractive", "claude"], default="extractive")
    args = parser.parse_args()
    # 段落里有各种语言的字符，Windows 控制台的编码不一定都能显示；显示不了的用 ? 代替，不要报错退出。
    sys.stdout.reconfigure(errors="replace")

    pipeline = load_pipeline(generator=args.generator, with_reranker=args.rerank)
    result = pipeline.ask(args.question, top_k=args.top_k, mode=args.mode, rerank=args.rerank)

    print(f"answer    {result.answer.text}")
    print(f"citations {list(result.answer.citations)}  generator={result.answer.generator}")
    if result.answer.evidence:
        print(f"evidence  {result.answer.evidence}")
    for number, hit in enumerate(result.hits, start=1):
        snippet = hit.chunk.text[:90].replace("\n", " ")
        print(f"[{number}] {hit.score:8.4f}  {hit.chunk.title}: {snippet}...")
    timing = "  ".join(f"{key}={value:.1f}ms" for key, value in result.timing_ms.items())
    print(f"timing    {timing}")


if __name__ == "__main__":
    main()
