"""Retrieval chain with source tracking."""

from __future__ import annotations

from typing import List, Optional

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from config import RETRIEVER_K


def get_retriever(vectorstore: FAISS, k: int = RETRIEVER_K):
    """Return a LangChain retriever backed by the FAISS index."""
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def retrieve_with_sources(
    vectorstore: FAISS, query: str, k: int = RETRIEVER_K
) -> List[dict]:
    """Retrieve relevant chunks and return them with metadata.

    Returns a list of dicts with keys: content, source, page, score.
    """
    results = vectorstore.similarity_search_with_score(query, k=k)
    output = []
    for doc, score in results:
        output.append(
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", None),
                "score": round(float(score), 4),
            }
        )
    return output


def format_sources_for_citation(retrieved: List[dict]) -> str:
    """Format retrieved results into a citation string the LLM can reference."""
    if not retrieved:
        return "No relevant documents found in the knowledge base."

    parts = []
    for i, item in enumerate(retrieved, 1):
        source = item["source"]
        page = item.get("page")
        page_str = f", p.{page}" if page is not None else ""
        parts.append(
            f"[Source {i}: {source}{page_str}]\n{item['content']}"
        )
    return "\n\n---\n\n".join(parts)
