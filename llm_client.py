
import logging
from functools import lru_cache

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

import config

logger = logging.getLogger(__name__)


# -----------------------------------------
# 1. GROQ CHAT MODEL
# -----------------------------------------

@lru_cache(maxsize=1)
def get_chat_model() -> ChatGroq:
    """
    Create or reuse the Groq chat model.

    Used for:
    - Query generation
    - Final answer generation

    Raises:
        ValueError: If GROQ_API_KEY is missing.
    """

    if not config.GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing.")

    return ChatGroq(
        model=config.GROQ_CHAT_MODEL,
        temperature=config.LLM_TEMPERATURE,
        api_key=config.GROQ_API_KEY,
    )


# -----------------------------------------
# 2. HUGGING FACE EMBEDDING MODEL
# -----------------------------------------

@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Create or reuse the Hugging Face embedding model.

    Used for:
    - Document embeddings
    - Query embeddings
    - Semantic vector search
    """

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        },
    )
