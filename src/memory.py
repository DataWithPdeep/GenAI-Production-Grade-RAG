
from typing import List

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

import config


def create_memory() -> InMemoryChatMessageHistory:
    """Create an empty conversation history."""
    return InMemoryChatMessageHistory()


def add_exchange(
    memory: InMemoryChatMessageHistory,
    question: str,
    answer: str,
) -> None:
    """Store one user question and assistant answer."""

    memory.add_user_message(question)
    memory.add_ai_message(answer)


def get_recent_messages(
    memory: InMemoryChatMessageHistory,
) -> List[BaseMessage]:
    """Return the most recent conversation messages."""

    window = config.MEMORY_WINDOW

    if window <= 0:
        return []

    return memory.messages[-(window * 2):]


def format_history(memory: InMemoryChatMessageHistory) -> str:
    """Convert recent messages into a formatted text history."""

    lines = []

    for message in get_recent_messages(memory):

        if isinstance(message, HumanMessage):
            lines.append(f"User: {message.content}")

        elif isinstance(message, AIMessage):
            lines.append(f"Assistant: {message.content[:300]}")

    return "\n".join(lines)


def clear_memory(memory: InMemoryChatMessageHistory) -> None:
    """Clear the complete conversation history."""

    memory.clear()
