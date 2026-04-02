import logging
import os
from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List

from app.core.retrieval import RetrievalEngine
from app.core.rag_chain import generate_answer
from app.core.ingestion import ingest_documents, load_bm25_index
from app.core.config import get_settings
from app.models.schemas import QueryRequest, QueryResponse, IngestResponse, HealthResponse

import chromadb
from chromadb.utils import embedding_functions
from app.core.ingestion import COLLECTION_NAME

logger = logging.getLogger(__name__)
router = APIRouter()

# Singleton retrieval engine (loaded once at startup)
_engine: RetrievalEngine = None


def get_engine() -> RetrievalEngine:
    global _engine
    if _engine is None:
        _engine = RetrievalEngine()
    return _engine


def reset_engine():
    global _engine
    _engine = None


@router.get("/health", response_model=HealthResponse)
def health_check():
    settings = get_settings()
    try:
        client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model
        )
        collection = client.get_collection(name=COLLECTION_NAME, embedding_function=ef)
        count = collection.count()
    except Exception:
        count = 0

    bm25_data = load_bm25_index()
    return HealthResponse(
        status="ok",
        collection_size=count,
        bm25_ready=bm25_data is not None,
    )


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    engine = get_engine()
    chunks = engine.retrieve(request.question)

    if not chunks:
        return QueryResponse(
            answer="I cannot find sufficient information in the provided USCIS documents to answer this question. Please consult USCIS.gov or an immigration attorney.",
            citations=[],
            chunks_used=0,
            model="none",
        )

    result = generate_answer(request.question, chunks)
    return QueryResponse(**result)


@router.post("/ingest", response_model=IngestResponse)
async def ingest_uploaded_docs(files: List[UploadFile] = File(...)):
    """Upload PDF files and ingest them into the vector store."""
    settings = get_settings()
    os.makedirs(settings.docs_dir, exist_ok=True)

    saved = []
    for file in files:
        if not file.filename.endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"{file.filename} is not a PDF.")
        dest = os.path.join(settings.docs_dir, file.filename)
        content = await file.read()
        with open(dest, "wb") as f:
            f.write(content)
        saved.append(dest)
        logger.info(f"Saved uploaded file: {dest}")

    # Re-ingest everything
    collection = ingest_documents(force=True)
    reset_engine()  # Force engine reload with new data

    return IngestResponse(
        message=f"Successfully ingested {len(saved)} file(s).",
        chunks_indexed=collection.count(),
    )


@router.post("/ingest/local", response_model=IngestResponse)
def ingest_local_docs(force: bool = False):
    """Ingest documents already present in the docs/ directory."""
    collection = ingest_documents(force=force)
    reset_engine()
    return IngestResponse(
        message="Local ingestion complete.",
        chunks_indexed=collection.count(),
    )
