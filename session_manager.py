"""
CogniSupport v2 — Session Manager
Manages per-user conversation histories for multi-session support.
"""

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory


# In-memory store: maps session_id → ChatMessageHistory
_session_store: dict[str, ChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """
    Retrieve or create a conversation history for the given session.

    Args:
        session_id: Unique identifier for the session (e.g., UUID).

    Returns:
        ChatMessageHistory instance for the session.
    """
    if session_id not in _session_store:
        _session_store[session_id] = ChatMessageHistory()
    return _session_store[session_id]


def clear_session(session_id: str) -> None:
    """
    Clear the conversation history for a specific session.

    Args:
        session_id: The session to clear.
    """
    if session_id in _session_store:
        _session_store[session_id].clear()


def clear_all_sessions() -> None:
    """Clear all session histories."""
    _session_store.clear()


def get_active_session_count() -> int:
    """Return the number of active sessions."""
    return len(_session_store)
