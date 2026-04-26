"""Conversation history management using a simple message list."""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from config import MEMORY_WINDOW_K


def get_or_create_history(session_state) -> list[BaseMessage]:
    if "chat_history" not in session_state:
        session_state["chat_history"] = []
    return session_state["chat_history"]


def append_exchange(session_state, user_input: str, ai_output: str) -> None:
    history = get_or_create_history(session_state)
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=ai_output))
    # Keep only the last k exchanges
    if len(history) > MEMORY_WINDOW_K * 2:
        session_state["chat_history"] = history[-(MEMORY_WINDOW_K * 2):]


def clear_memory(session_state) -> None:
    session_state["chat_history"] = []
    session_state.pop("messages", None)
