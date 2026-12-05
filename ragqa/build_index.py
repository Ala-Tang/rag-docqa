"""建索引：读 SQuAD，切块，算向量，写到 data/index/<名字>/。

    uv run python -m ragqa.build_index
    uv run python -m ragqa.build_index --chunking sentence_window --window 3 --overlap 1 --name sentwin
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from ragqa import config
from ragqa.chunking import make_chunks
from ragqa.data import load_squad
from ragqa.embed import Embedder, FastEmbedEmbedder
from ragqa.store import save_index


def build(
    squad_path: Path,
    index_dir: Path,
    embedder: Embedder,
    chunking: str = "paragraph",
    window: int = 3,
    overlap: int = 1,
) -> dict:
    passages, _ = load_squad(squad_path)
    chunks = make_chunks(passages, strategy=chunking, window=window, overlap=overlap)
    started = time.perf_counter()
    matrix = embedder.embed_passages([chunk.text for chunk in chunks])
    embed_seconds = time.perf_counter() - started
    meta = {
        "embedder": embedder.name,
        "chunking": chunking,
        "window": window if chunking == "sentence_window" else None,
        "overlap": overlap if chunking == "sentence_window" else None,
        "passages": len(passages),
    }
    save_index(index_dir, chunks, matrix, meta)
    return {**meta, "chunks": len(chunks), "dim": int(matrix.shape[1]), "embed_seconds": round(embed_seconds, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the retrieval index from SQuAD paragraphs.")
    parser.add_argument("--chunking", choices=["paragraph", "sentence_window"], default="paragraph")
    parser.add_argument("--window", type=int, default=3, help="sentences per chunk (sentence_window)")
    parser.add_argument("--overlap", type=int, default=1, help="sentences shared by neighbouring chunks")
    parser.add_argument("--name", default="paragraph", help="index folder name under data/index/")
    args = parser.parse_args()

    if not config.SQUAD_PATH.exists():
        raise SystemExit("SQuAD file not found; run `uv run python -m ragqa.download` first")
    index_dir = config.INDEX_DIR / args.name
    summary = build(
        config.SQUAD_PATH, index_dir, FastEmbedEmbedder(), args.chunking, args.window, args.overlap
    )
    for key, value in summary.items():
        print(f"{key:14}{value}")
    size = (index_dir / "embeddings.npy").stat().st_size
    print(f"{'index_dir':14}{index_dir}")
    print(f"{'matrix_bytes':14}{size}")


if __name__ == "__main__":
    main()
