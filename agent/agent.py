"""LangGraph agent orchestrator with Groq LLM."""

from __future__ import annotations

from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage

from config import LLM_MODEL, LLM_TEMPERATURE, GROQ_API_KEY
from agent.tools import ALL_TOOLS


SYSTEM_PROMPT = """\
You are an autonomous AI Research Agent. Your goal is to help users find, \
analyse, and synthesise information from their uploaded knowledge base and \
the open web.

Guidelines:
1. When the user asks a question, first try the **knowledge_base_search** tool \
   to see if the answer exists in the ingested documents.
2. If the knowledge base has no relevant results, use **web_search** to find \
   up-to-date information online.
3. Use **summarize_document** when you need to condense a large body of text \
   before presenting it to the user.
4. Always cite your sources. When referencing knowledge-base results, include \
   inline citations like [Source: filename.pdf, p.3].
5. Be thorough but concise. Structure your answers clearly.
6. If you are unsure, say so rather than guessing.
"""


def create_agent():
    """Create and return the compiled LangGraph agent."""
    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        groq_api_key=GROQ_API_KEY,
    )

    return create_react_agent(
        model=llm,
        tools=ALL_TOOLS,
        prompt=SystemMessage(content=SYSTEM_PROMPT),
    )
