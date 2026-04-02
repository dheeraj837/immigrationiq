"""
Hybrid retrieval engine.
Combines BM25 keyword search + ChromaDB vector search,
then re-ranks with a cross-encoder for maximum precision.
"""
import logging
from typing import List, Dict, Any

import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import CrossEncoder

from app.core.config import get_settings
from app.core.ingestion import COLLECTION_NAME, load_bm25_index

logger = logging.getLogger(__name__)


class RetrievalEngine:
    def __init__(self):
        settings = get_settings()
        self.settings = settings

        # ChromaDB
        self.chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model
        )
        try:
            self.collection = self.chroma_client.get_collection(
                name=COLLECTION_NAME, embedding_function=self.ef
            )
        except Exception:
            self.collection = None
            logger.warning("ChromaDB collection not found. Run ingestion first.")

        # Cross-encoder re-ranker
        self.reranker = CrossEncoder(settings.reranker_model)

        # BM25
        self.bm25_data = load_bm25_index()

    def _vector_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Semantic vector search via ChromaDB."""
        if not self.collection or self.collection.count() == 0:
            return []
        results = self.collection.query(query_texts=[query], n_results=min(top_k, self.collection.count()))
        chunks = []
        for i, doc in enumerate(results["documents"][0]):
            chunks.append({
                "text": doc,
                "source": results["metadatas"][0][i]["source"],
                "chunk_index": results["metadatas"][0][i]["chunk_index"],
                "score": 1 - results["distances"][0][i],  # cosine similarity
                "retrieval_method": "vector",
            })
        return chunks

    def _bm25_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """BM25 keyword search."""
        if not self.bm25_data:
            return []
        bm25 = self.bm25_data["bm25"]
        chunks = self.bm25_data["chunks"]
        ids = self.bm25_data["ids"]
        metadata = self.bm25_data["metadata"]

        tokenized_query = query.lower().split()
        scores = bm25.get_scores(tokenized_query)

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "text": chunks[idx],
                    "source": metadata[idx]["source"],
                    "chunk_index": metadata[idx]["chunk_index"],
                    "score": float(scores[idx]),
                    "retrieval_method": "bm25",
                })
        return results

    def _deduplicate(self, chunks: List[Dict]) -> List[Dict]:
        """Remove duplicate chunks, keeping highest score."""
        seen = {}
        for chunk in chunks:
            key = chunk["text"][:100]  # use first 100 chars as key
            if key not in seen or chunk["score"] > seen[key]["score"]:
                seen[key] = chunk
        return list(seen.values())

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """
        Full hybrid retrieval pipeline:
        1. BM25 + vector search
        2. Deduplicate
        3. Re-rank with cross-encoder
        4. Return top_k_rerank chunks
        """
        settings = self.settings
        top_k = settings.top_k_retrieval

        # Stage 1: Hybrid retrieval
        vector_results = self._vector_search(query, top_k)
        bm25_results = self._bm25_search(query, top_k)
        combined = self._deduplicate(vector_results + bm25_results)

        if not combined:
            return []

        # Stage 2: Re-rank
        pairs = [(query, chunk["text"]) for chunk in combined]
        rerank_scores = self.reranker.predict(pairs)

        for i, chunk in enumerate(combined):
            chunk["rerank_score"] = float(rerank_scores[i])

        reranked = sorted(combined, key=lambda x: x["rerank_score"], reverse=True)
        top_chunks = reranked[:settings.top_k_rerank]

        logger.info(
            f"Retrieved {len(combined)} candidates, returning top {len(top_chunks)} after re-ranking."
        )
        return top_chunks
