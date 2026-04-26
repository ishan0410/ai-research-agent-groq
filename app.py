"""Streamlit dashboard — main entry point for the AI Research Agent."""

from __future__ import annotations

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from config import validate_api_key, FAISS_INDEX_DIR
from rag.ingest import load_uploaded_file, load_url, chunk_documents
from rag.vectorstore import (
    create_vectorstore,
    save_vectorstore,
    load_vectorstore,
    add_documents,
    get_document_count,
)
from agent.tools import set_vectorstore
from agent.memory import get_or_create_history, append_exchange, clear_memory
from agent.agent import create_agent


# ── Helper ───────────────────────────────────────────────────────────────────
def _build_sources_markdown(messages) -> str:
    """Extract tool calls and results from the message list into readable markdown."""
    parts: list[str] = []
    step = 1
    for msg in messages:
        if isinstance(msg, ToolMessage):
            parts.append(f"**Step {step} — Tool: `{msg.name}`**")
            obs_text = str(msg.content)
            if len(obs_text) > 2000:
                obs_text = obs_text[:2000] + "… *(truncated)*"
            parts.append(f"*Output:*\n```\n{obs_text}\n```")
            parts.append("---")
            step += 1
    return "\n\n".join(parts)


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide",
)

# ── API key check ────────────────────────────────────────────────────────────
if not validate_api_key():
    st.error(
        "**Groq API key not found.** "
        "Please add your `GROQ_API_KEY` to the `.env` file. "
        "Get a free key at https://console.groq.com"
    )
    st.stop()


# ── Vectorstore management ───────────────────────────────────────────────────
@st.cache_resource
def _load_vectorstore_cached():
    return load_vectorstore()


def get_active_vectorstore():
    if "vectorstore" not in st.session_state:
        st.session_state["vectorstore"] = _load_vectorstore_cached()
    return st.session_state["vectorstore"]


def refresh_vectorstore(vs):
    st.session_state["vectorstore"] = vs
    set_vectorstore(vs)
    save_vectorstore(vs)
    _load_vectorstore_cached.clear()


# Inject vectorstore into tools on every run
vs = get_active_vectorstore()
set_vectorstore(vs)


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Knowledge Base")

    doc_count = get_document_count(vs)
    st.metric("Vectors in index", doc_count)

    st.divider()

    # ── File upload ──────────────────────────────────────────────────────────
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        key="file_uploader",
    )

    if st.button("Ingest Documents", disabled=not uploaded_files):
        with st.spinner("Processing files..."):
            all_docs = []
            for uf in uploaded_files:
                try:
                    docs = load_uploaded_file(uf)
                    all_docs.extend(docs)
                    st.success(f"Loaded **{uf.name}** ({len(docs)} pages/sections)")
                except Exception as e:
                    st.error(f"Failed to load {uf.name}: {e}")

            if all_docs:
                chunks = chunk_documents(all_docs)
                current_vs = get_active_vectorstore()
                if current_vs is None:
                    current_vs = create_vectorstore(chunks)
                else:
                    add_documents(current_vs, chunks)
                refresh_vectorstore(current_vs)
                st.success(f"Ingested **{len(chunks)}** chunks into the knowledge base.")
                st.rerun()

    st.divider()

    # ── URL ingestion ────────────────────────────────────────────────────────
    st.subheader("Add Web Page")
    url_input = st.text_input("Enter a URL", placeholder="https://example.com/article")

    if st.button("Add URL", disabled=not url_input):
        with st.spinner("Fetching and processing URL..."):
            try:
                docs = load_url(url_input)
                chunks = chunk_documents(docs)
                current_vs = get_active_vectorstore()
                if current_vs is None:
                    current_vs = create_vectorstore(chunks)
                else:
                    add_documents(current_vs, chunks)
                refresh_vectorstore(current_vs)
                st.success(f"Ingested **{len(chunks)}** chunks from URL.")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to load URL: {e}")

    st.divider()

    # ── Clear knowledge base ─────────────────────────────────────────────────
    if st.button("Clear Knowledge Base", type="secondary"):
        import shutil, os

        if os.path.exists(FAISS_INDEX_DIR):
            shutil.rmtree(FAISS_INDEX_DIR)
        st.session_state.pop("vectorstore", None)
        _load_vectorstore_cached.clear()
        set_vectorstore(None)
        st.success("Knowledge base cleared.")
        st.rerun()


# ── Main chat area ───────────────────────────────────────────────────────────
st.title("🔬 AI Research Agent")
st.caption(
    "Ask questions about your uploaded documents or the web. "
    "The agent will autonomously choose the best tool to answer."
)

# Initialise chat history
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Render previous messages
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Sources & Reasoning"):
                st.markdown(msg["sources"])

# Clear conversation button
col1, col2 = st.columns([6, 1])
with col2:
    if st.button("Clear Chat"):
        clear_memory(st.session_state)
        st.rerun()

# ── Chat input ───────────────────────────────────────────────────────────────
if user_input := st.chat_input("Ask a research question..."):
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Build message list: history + new user message
    history = get_or_create_history(st.session_state)
    input_messages = history + [HumanMessage(content=user_input)]

    agent = create_agent()

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = agent.invoke({"messages": input_messages})
            except Exception as e:
                st.error(f"Agent error: {e}")
                st.stop()

        response_messages = response.get("messages", [])
        answer = ""
        for msg in reversed(response_messages):
            if isinstance(msg, AIMessage) and msg.content:
                answer = msg.content
                break

        st.markdown(answer)

        sources_md = _build_sources_markdown(response_messages)
        if sources_md:
            with st.expander("Sources & Reasoning"):
                st.markdown(sources_md)

    # Save exchange to history
    append_exchange(st.session_state, user_input, answer)
    st.session_state["messages"].append(
        {"role": "assistant", "content": answer, "sources": sources_md}
    )
