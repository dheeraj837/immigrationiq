"""
RAG chain: takes retrieved chunks + query, calls Claude API,
enforces citations, refuses to answer if evidence is insufficient.
"""
import logging
from typing import List, Dict, Any

import anthropic

from app.core.config import get_settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are ImmigrationIQ, an expert assistant for U.S. immigration questions powered by official USCIS documents.

RULES YOU MUST FOLLOW:
1. Answer ONLY using the provided context chunks. Never use outside knowledge.
2. Every factual claim must cite its source using [Source: filename, chunk N] format.
3. If the context chunks do not contain enough information to answer the question, respond ONLY with: "I cannot find sufficient information in the provided USCIS documents to answer this question. Please consult USCIS.gov or an immigration attorney."
4. Never speculate, hallucinate, or make up information.
5. Be precise and helpful. Immigration questions have real consequences for people's lives.
6. If answering about eligibility, forms, deadlines, or fees, always recommend verifying with the official USCIS website as policies change.

FORMAT:
- Give a clear, direct answer first.
- Then provide citations at the end in a "Sources:" section.
- Use plain language. Many users may not be lawyers."""


def build_context_block(chunks: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks into a numbered context block."""
    if not chunks:
        return "No relevant context found."
    lines = []
    for i, chunk in enumerate(chunks):
        lines.append(f"[Chunk {i+1} | Source: {chunk['source']}, chunk #{chunk['chunk_index']}]")
        lines.append(chunk["text"])
        lines.append("")
    return "\n".join(lines)


def generate_answer(query: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Call Claude API with retrieved context.
    Returns answer text + structured citation list.
    """
    settings = get_settings()
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    context = build_context_block(chunks)

    user_message = f"""CONTEXT DOCUMENTS:
{context}

QUESTION: {query}

Remember: cite every claim with [Source: filename, chunk N]. If the context doesn't support an answer, say so explicitly."""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    answer_text = response.content[0].text

    # Build structured citation list from the chunks actually used
    citations = [
        {
            "source": chunk["source"],
            "chunk_index": chunk["chunk_index"],
            "preview": chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"],
            "rerank_score": chunk.get("rerank_score", 0),
            "retrieval_method": chunk.get("retrieval_method", "unknown"),
        }
        for chunk in chunks
    ]

    return {
        "answer": answer_text,
        "citations": citations,
        "chunks_used": len(chunks),
        "model": "claude-opus-4-5",
    }
