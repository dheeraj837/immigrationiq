from pydantic import BaseModel
from typing import List, Optional


class QueryRequest(BaseModel):
    question: str


class Citation(BaseModel):
    source: str
    chunk_index: int
    preview: str
    rerank_score: float
    retrieval_method: str


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    chunks_used: int
    model: str


class IngestResponse(BaseModel):
    message: str
    chunks_indexed: int


class HealthResponse(BaseModel):
    status: str
    collection_size: int
    bm25_ready: bool
