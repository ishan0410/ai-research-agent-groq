"""Custom tools for the LangChain agent.

1. knowledge_base_search — queries the FAISS vectorstore
2. web_search — DuckDuckGo for real-time information
3. summarize_document — LLM-powered summarisation
"""

from __future__ import annotations

from typing import Optional

from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage

from config import LLM_MODEL, LLM_TEMPERATURE, GROQ_API_KEY, RETRIEVER_K
from rag.retriever import retrieve_with_sources, format_sources_for_citation


# ---------------------------------------------------------------------------
# Module-level reference to the active vectorstore.
# Set at runtime by the Streamlit app via `set_vectorstore()`.
# ---------------------------------------------------------------------------
_vectorstore = None


def set_vectorstore(vs):
    """Inject the current FAISS vectorstore so tools can access it."""
    global _vectorstore
    _vectorstore = vs


def get_vectorstore():
    return _vectorstore


# ---------------------------------------------------------------------------
# Tool 1 — Knowledge Base Search
# ---------------------------------------------------------------------------
@tool
def knowledge_base_search(query: str) -> str:
    """Search the ingested knowledge base for information relevant to the query.

    Use this tool when the user asks about topics that might be covered in the
    uploaded documents.  Returns relevant text chunks with source citations.
    """
    if _vectorstore is None:
        return "No documents have been ingested into the knowledge base yet. Try using web_search instead."

    results = retrieve_with_sources(_vectorstore, query, k=RETRIEVER_K)
    if not results:
        return "No relevant results found in the knowledge base."

    return format_sources_for_citation(results)


# ---------------------------------------------------------------------------
# Tool 2 — Web Search (DuckDuckGo)
# ---------------------------------------------------------------------------
_ddg_search = DuckDuckGoSearchRun()


@tool
def web_search(query: str) -> str:
    """Search the web using DuckDuckGo for real-time or up-to-date information.

    Use this tool when the knowledge base doesn't have relevant information,
    or when the user asks about current events, recent news, or topics not
    covered by the uploaded documents.
    """
    try:
        return _ddg_search.run(query)
    except Exception as e:
        return f"Web search failed: {e}"


# ---------------------------------------------------------------------------
# Tool 3 — Summarize Document
# ---------------------------------------------------------------------------
@tool
def summarize_document(text: str) -> str:
    """Summarize a long piece of text into a concise overview.

    Use this tool when you have a large block of text (from the knowledge base
    or from web search results) and need to provide a shorter summary to the user.
    """
    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        groq_api_key=GROQ_API_KEY,
    )
    message = HumanMessage(
        content=(
            "Please provide a concise, well-structured summary of the following text. "
            "Preserve key facts, figures, and conclusions.\n\n"
            f"---\n{text}\n---"
        )
    )
    response = llm.invoke([message])
    return response.content


# ---------------------------------------------------------------------------
# Convenience list for the agent
# ---------------------------------------------------------------------------
ALL_TOOLS = [knowledge_base_search, web_search, summarize_document]
