"""
Document ingestion pipeline.
Loads PDFs from docs/, chunks them, embeds them, stores in ChromaDB.
Also builds a BM25 index for hybrid retrieval.
"""
import os
import pickle
import logging
from pathlib import Path
from typing import List

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from app.core.config import get_settings

logger = logging.getLogger(__name__)

CHUNK_SIZE = 600       # tokens approx (chars / 4)
CHUNK_OVERLAP = 100
COLLECTION_NAME = "uscis_docs"
BM25_INDEX_PATH = "./data/bm25_index.pkl"


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks by character count."""
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i: i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def _extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file."""
    reader = PdfReader(pdf_path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())
    return "\n\n".join(pages)


def ingest_documents(docs_dir: str = None, force: bool = False):
    """
    Ingest all PDFs in docs_dir into ChromaDB and build BM25 index.
    Skips if already ingested unless force=True.
    """
    settings = get_settings()
    docs_dir = docs_dir or settings.docs_dir
    Path(docs_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=settings.embedding_model
    )

    # Check if collection already exists and has data
    try:
        collection = client.get_collection(name=COLLECTION_NAME, embedding_function=ef)
        if collection.count() > 0 and not force:
            logger.info(f"Collection already has {collection.count()} chunks. Skipping ingestion.")
            return collection
        else:
            client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(name=COLLECTION_NAME, embedding_function=ef)

    pdf_files = list(Path(docs_dir).glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDF files found in {docs_dir}. Add USCIS PDFs to get started.")
        return collection

    all_chunks = []
    all_ids = []
    all_metadata = []

    for pdf_path in pdf_files:
        logger.info(f"Processing: {pdf_path.name}")
        try:
            text = _extract_text_from_pdf(str(pdf_path))
            chunks = _chunk_text(text)
            for i, chunk in enumerate(chunks):
                chunk_id = f"{pdf_path.stem}_chunk_{i}"
                all_chunks.append(chunk)
                all_ids.append(chunk_id)
                all_metadata.append({
                    "source": pdf_path.name,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                })
            logger.info(f"  -> {len(chunks)} chunks from {pdf_path.name}")
        except Exception as e:
            logger.error(f"Failed to process {pdf_path.name}: {e}")

    if all_chunks:
        # Batch insert into ChromaDB (max 500 at a time)
        batch_size = 500
        for start in range(0, len(all_chunks), batch_size):
            end = start + batch_size
            collection.add(
                documents=all_chunks[start:end],
                ids=all_ids[start:end],
                metadatas=all_metadata[start:end],
            )

        # Build and persist BM25 index
        tokenized = [doc.lower().split() for doc in all_chunks]
        bm25 = BM25Okapi(tokenized)
        bm25_data = {"bm25": bm25, "chunks": all_chunks, "ids": all_ids, "metadata": all_metadata}
        with open(BM25_INDEX_PATH, "wb") as f:
            pickle.dump(bm25_data, f)

        logger.info(f"Ingestion complete. {len(all_chunks)} total chunks indexed.")
    else:
        logger.warning("No chunks were created. Check your PDF files.")

    return collection


def load_bm25_index():
    """Load persisted BM25 index from disk."""
    if not os.path.exists(BM25_INDEX_PATH):
        return None
    with open(BM25_INDEX_PATH, "rb") as f:
        return pickle.load(f)
