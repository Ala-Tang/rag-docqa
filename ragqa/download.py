"""下载评测数据和模型。整个项目里只有这个脚本会访问网络。

    uv run python -m ragqa.download                # SQuAD + 向量模型 + 重排模型
    uv run python -m ragqa.download --skip-models  # 只要数据集

SQuAD 只从官方地址下载，不找镜像。先写到临时文件，确认能解析之后再改名，
这样中途断掉不会留下一个看起来存在、实际损坏的数据文件。
两个模型由 fastembed 从 Hugging Face 下载到 data/models/。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from ragqa import config


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def folder_bytes(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())


def download_squad(url: str = config.SQUAD_URL, dest: Path = config.SQUAD_PATH, force: bool = False) -> Path:
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": "rag-docqa-downloader"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
        while True:
            block = response.read(1 << 16)
            if not block:
                break
            out.write(block)
    # 官方文件是 {"version": "1.1", "data": [...]}；不是这个结构就说明拿到的不是数据集。
    with partial.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("version") != "1.1" or not isinstance(payload.get("data"), list):
        partial.unlink()
        raise ValueError(f"downloaded file from {url} is not SQuAD v1.1")
    partial.replace(dest)
    return dest


def download_models(include_reranker: bool = True) -> list[str]:
    """把模型拉到本地缓存。之后其他命令都用 local_files_only 读取，不再联网。"""
    from ragqa.embed import FastEmbedEmbedder
    from ragqa.rerank import CrossEncoderReranker

    names = [FastEmbedEmbedder(allow_download=True).name]
    if include_reranker:
        names.append(CrossEncoderReranker(allow_download=True).name)
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SQuAD v1.1 dev and the two ONNX models.")
    parser.add_argument("--force", action="store_true", help="re-download SQuAD even if the file exists")
    parser.add_argument("--skip-models", action="store_true", help="only download the dataset")
    parser.add_argument("--skip-reranker", action="store_true", help="do not download the cross-encoder")
    args = parser.parse_args()

    path = download_squad(force=args.force)
    print(f"squad   {path}")
    print(f"source  {config.SQUAD_URL}")
    print(f"size    {path.stat().st_size} bytes")
    print(f"sha256  {sha256_of(path)}")
    if args.skip_models:
        return
    for name in download_models(include_reranker=not args.skip_reranker):
        print(f"model   {name}")
    for folder in sorted(config.MODEL_CACHE_DIR.glob("models--*")):
        print(f"cache   {folder.name}  {folder_bytes(folder)} bytes")


if __name__ == "__main__":
    main()
