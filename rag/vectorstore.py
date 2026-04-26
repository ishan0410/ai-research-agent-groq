"""FAISS vectorstore creation, persistence, and querying."""

from __future__ import annotations

import os
from typing import List, Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import EMBEDDING_MODEL, FAISS_INDEX_DIR


def _get_embeddings() -> HuggingFaceEmbeddings:
    """Return the configured embedding model (local, no API key needed)."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def create_vectorstore(documents: List[Document]) -> FAISS:
    """Create a new FAISS index from a list of documents."""
    embeddings = _get_embeddings()
    vectorstore = FAISS.from_documents(documents, embeddings)
    return vectorstore


def save_vectorstore(vectorstore: FAISS, path: str = FAISS_INDEX_DIR) -> None:
    """Persist the FAISS index to disk."""
    os.makedirs(path, exist_ok=True)
    vectorstore.save_local(path)


def load_vectorstore(path: str = FAISS_INDEX_DIR) -> Optional[FAISS]:
    """Load a FAISS index from disk. Returns None if it doesn't exist."""
    index_file = os.path.join(path, "index.faiss")
    if not os.path.exists(index_file):
        return None
    embeddings = _get_embeddings()
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)


def add_documents(vectorstore: FAISS, documents: List[Document]) -> FAISS:
    """Add new documents to an existing FAISS index."""
    vectorstore.add_documents(documents)
    return vectorstore


def get_document_count(vectorstore: Optional[FAISS]) -> int:
    """Return the number of vectors in the index."""
    if vectorstore is None:
        return 0
    return vectorstore.index.ntotal


def similarity_search_with_scores(
    vectorstore: FAISS, query: str, k: int = 4
) -> List[tuple[Document, float]]:
    """Run similarity search and return (document, score) pairs."""
    return vectorstore.similarity_search_with_score(query, k=k)
