"""Document loading and chunking pipeline.

Supports PDF, TXT, Markdown files and web URLs.
"""

from __future__ import annotations

import os
import tempfile
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    WebBaseLoader,
)

from config import CHUNK_SIZE, CHUNK_OVERLAP


def _get_loader(file_path: str):
    """Return the appropriate LangChain loader for a given file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return PyPDFLoader(file_path)
    elif ext == ".txt":
        return TextLoader(file_path, encoding="utf-8")
    elif ext == ".md":
        return UnstructuredMarkdownLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def load_file(file_path: str) -> List[Document]:
    """Load a single file and return a list of LangChain Documents."""
    loader = _get_loader(file_path)
    docs = loader.load()
    # Ensure every document carries its source filename
    filename = os.path.basename(file_path)
    for doc in docs:
        doc.metadata.setdefault("source", filename)
    return docs


def load_uploaded_file(uploaded_file) -> List[Document]:
    """Load a Streamlit UploadedFile by writing it to a temp path first."""
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    try:
        docs = load_file(tmp_path)
        # Override source with the original upload name
        for doc in docs:
            doc.metadata["source"] = uploaded_file.name
        return docs
    finally:
        os.unlink(tmp_path)


def load_url(url: str) -> List[Document]:
    """Load a web page and return Documents."""
    loader = WebBaseLoader(url)
    docs = loader.load()
    for doc in docs:
        doc.metadata.setdefault("source", url)
    return docs


def chunk_documents(documents: List[Document]) -> List[Document]:
    """Split documents into chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        add_start_index=True,
    )
    return splitter.split_documents(documents)
