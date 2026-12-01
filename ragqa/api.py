"""FastAPI 服务。

    uv run uvicorn ragqa.api:app

POST /ask    提问，返回答案、引用的段落和分数、各阶段耗时
GET  /health 服务状态

环境变量 RAGQA_GENERATOR 选生成器：extractive（默认，离线）或 claude（需要 API 凭据，未实测）。
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ragqa.llm import GenerationError
from ragqa.pipeline import RagPipeline, load_pipeline
from ragqa.retriever import RerankerUnavailable


class AskRequest(BaseModel):
    # extra="forbid"：字段名拼错（比如 topk）时直接报错，而不是悄悄用默认值。
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    rerank: bool = False

    @field_validator("question")
    @classmethod
    def must_contain_text(cls, value: str) -> str:
        if not any(ch.isalnum() for ch in value):
            raise ValueError("question must contain at least one letter or digit")
        return value


class PassageOut(BaseModel):
    number: int  # 答案里 [n] 引用的就是这个编号
    pid: int
    title: str
    text: str
    score: float
    scores: dict[str, float]
    cited: bool


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    citations: list[int]
    evidence: str
    passages: list[PassageOut]
    mode: str
    reranked: bool
    generator: str
    timing_ms: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    chunks: int
    embedder: str
    reranker: str | None
    generator: str


def create_app(pipeline: RagPipeline | None = None) -> FastAPI:
    """传入 pipeline 时直接使用（测试用小索引）；不传则在启动时从磁盘加载。"""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "pipeline", None) is None:
            # 模型和索引只在启动时加载一次，不在每个请求里加载。
            app.state.pipeline = load_pipeline(generator=os.environ.get("RAGQA_GENERATOR", "extractive"))
        yield

    app = FastAPI(title="rag-docqa", version="0.1.0", lifespan=lifespan)
    app.state.pipeline = pipeline

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        current: RagPipeline = request.app.state.pipeline
        retriever = current.retriever
        return HealthResponse(
            status="ok",
            chunks=len(retriever.chunks),
            embedder=retriever.embedder.name,
            reranker=retriever.reranker.name if retriever.reranker else None,
            generator=current.generator.name,
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request) -> AskResponse:
        current: RagPipeline = request.app.state.pipeline
        try:
            result = current.ask(body.question, top_k=body.top_k, mode=body.mode, rerank=body.rerank)
        except RerankerUnavailable as exc:
            # 请求本身的问题：要了一个这台服务没有的功能。
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except GenerationError as exc:
            # 上游（大模型）的问题，不是请求的问题，所以是 502 而不是 4xx。
            raise HTTPException(status_code=502, detail={"kind": exc.kind, "message": str(exc)}) from exc

        cited = set(result.answer.citations)
        passages = [
            PassageOut(
                number=number,
                pid=hit.chunk.pid,
                title=hit.chunk.title,
                text=hit.chunk.text,
                score=hit.score,
                scores=hit.scores,
                cited=number in cited,
            )
            for number, hit in enumerate(result.hits, start=1)
        ]
        return AskResponse(
            question=body.question,
            answer=result.answer.text,
            refused=result.answer.refused,
            citations=list(result.answer.citations),
            evidence=result.answer.evidence,
            passages=passages,
            mode=body.mode,
            reranked=body.rerank,
            generator=result.answer.generator,
            timing_ms={key: round(value, 2) for key, value in result.timing_ms.items()},
        )

    return app


app = create_app()
