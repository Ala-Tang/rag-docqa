"""索引的落盘和读取。

一个索引目录里有三个文件：
    chunks.jsonl     每行一个块（文本和它所属的段落）
    embeddings.npy   块向量矩阵，第 i 行对应第 i 个块
    meta.json        向量模型的名字、切块方式、块文本的指纹

BM25 的倒排表不落盘：两千个段落重建一次不到一秒，没必要再多维护一种文件格式。
向量矩阵要跑模型才能得到，所以缓存下来。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ragqa import config
from ragqa.bm25 import BM25Index
from ragqa.chunking import Chunk
from ragqa.dense import DenseIndex
from ragqa.embed import Embedder
from ragqa.rerank import Reranker
from ragqa.retriever import Retriever
from ragqa.tokenizer import Tokenizer


class IndexNotReady(RuntimeError):
    """索引目录缺文件，或者文件之间对不上。"""


def fingerprint(texts: Sequence[str]) -> str:
    """块文本的指纹。读取时用它确认向量矩阵和文本是同一批数据算出来的。"""
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def save_index(index_dir: Path, chunks: Sequence[Chunk], matrix: np.ndarray, meta: dict) -> None:
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    np.save(index_dir / "embeddings.npy", np.asarray(matrix, dtype=np.float32))
    full_meta = {
        **meta,
        "chunks": len(chunks),
        "dim": int(matrix.shape[1]),
        "fingerprint": fingerprint([chunk.text for chunk in chunks]),
    }
    (index_dir / "meta.json").write_text(json.dumps(full_meta, indent=2), encoding="utf-8")


def load_index(index_dir: Path) -> tuple[list[Chunk], np.ndarray, dict]:
    index_dir = Path(index_dir)
    try:
        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        with (index_dir / "chunks.jsonl").open("r", encoding="utf-8") as handle:
            chunks = [Chunk(**json.loads(line)) for line in handle if line.strip()]
        matrix = np.load(index_dir / "embeddings.npy")
    except FileNotFoundError as exc:
        raise IndexNotReady(
            f"no index at {index_dir}; run `uv run python -m ragqa.build_index` first"
        ) from exc
    if matrix.shape[0] != len(chunks):
        raise IndexNotReady(f"{len(chunks)} chunks but {matrix.shape[0]} embedding rows in {index_dir}")
    if meta.get("fingerprint") != fingerprint([chunk.text for chunk in chunks]):
        raise IndexNotReady(f"chunk texts in {index_dir} do not match the cached embeddings; rebuild the index")
    return chunks, matrix, meta


def build_retriever(
    chunks: Sequence[Chunk],
    matrix: np.ndarray,
    embedder: Embedder,
    reranker: Reranker | None = None,
    tokenizer: Tokenizer | None = None,
    k1: float = config.BM25_K1,
    b: float = config.BM25_B,
) -> Retriever:
    """用块和已经算好的向量拼出检索器。BM25 的倒排表在这里现建。"""
    bm25 = BM25Index.build([chunk.text for chunk in chunks], tokenizer=tokenizer, k1=k1, b=b)
    return Retriever(chunks, bm25, DenseIndex(matrix), embedder, reranker=reranker)
