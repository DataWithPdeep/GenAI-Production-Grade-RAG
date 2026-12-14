
import logging
from typing import Dict, List

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore

import config
from llm_client import get_chat_model

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 1. MULTI QUERY PROMPT
# --------------------------------------------------

MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rewrite search queries for a document search engine.\n"
            "Given a user question, write {num_variants} alternative versions "
            "using different wording or synonyms while keeping the same meaning.\n"
            "Use conversation history to make follow-up questions standalone.\n"
            "Return one query per line. No numbering or extra text.",
        ),
        (
            "human",
            "Conversation history:\n{history}\n\n"
            "User question: {question}",
        ),
    ]
)


# --------------------------------------------------
# 2. GENERATE QUERY VARIANTS
# --------------------------------------------------

def generate_query_variants(
    question: str,
    history: str = "",
) -> List[str]:

    queries = [question]

    try:
        chain = (
            MULTI_QUERY_PROMPT
            | get_chat_model()
            | StrOutputParser()
        )

        response = chain.invoke(
            {
                "question": question,
                "history": history or "(None)",
                "num_variants": config.NUM_QUERY_VARIANTS,
            }
        )

        for line in response.splitlines():
            cleaned = line.strip(" -*0123456789.").strip()

            if cleaned and cleaned.lower() != question.lower():
                if cleaned.lower() not in [q.lower() for q in queries]:
                    queries.append(cleaned)

    except Exception as e:
        logger.warning(
            "Multi-query generation failed: %s. "
            "Using original query only.",
            e,
        )

    return queries[:config.NUM_QUERY_VARIANTS + 1]


# --------------------------------------------------
# 3. BUILD BM25 KEYWORD RETRIEVER
# --------------------------------------------------

def build_keyword_retriever(
    children: List[Document],
) -> BM25Retriever:

    if not children:
        raise ValueError("No child documents available for BM25.")

    retriever = BM25Retriever.from_documents(children)
    retriever.k = config.BM25_TOP_K

    return retriever


# --------------------------------------------------
# 4. VECTOR SEARCH
# --------------------------------------------------

def search_vector_store(
    store: VectorStore,
    query: str,
    k: int,
) -> List[Document]:

    try:
        return store.similarity_search(query, k=k)

    except Exception as e:
        logger.warning("Vector search failed: %s", e)
        return []


# --------------------------------------------------
# 5. KEYWORD SEARCH
# --------------------------------------------------

def search_keywords(
    retriever: BM25Retriever,
    query: str,
) -> List[Document]:

    try:
        return retriever.invoke(query)

    except Exception as e:
        logger.warning("Keyword search failed: %s", e)
        return []


# --------------------------------------------------
# 6. RECIPROCAL RANK FUSION
# --------------------------------------------------

def fuse_results(
    ranked_lists: List[List[Document]],
    top_k: int,
) -> List[Document]:

    rrf_constant = 60

    scores: Dict[str, float] = {}
    documents: Dict[str, Document] = {}

    for ranked_list in ranked_lists:

        for position, document in enumerate(ranked_list):

            chunk_id = document.metadata.get("chunk_id")

            if not chunk_id:
                chunk_id = document.page_content[:80]

            scores[chunk_id] = (
                scores.get(chunk_id, 0.0)
                + 1.0 / (rrf_constant + position + 1)
            )

            documents[chunk_id] = document

    best_ids = sorted(
        scores,
        key=lambda key: scores[key],
        reverse=True,
    )[:top_k]

    return [documents[chunk_id] for chunk_id in best_ids]


# --------------------------------------------------
# 7. HYBRID RETRIEVAL
# --------------------------------------------------

def hybrid_retrieve(
    queries: List[str],
    store: VectorStore,
    keyword_retriever: BM25Retriever,
) -> List[Document]:

    ranked_lists: List[List[Document]] = []

    for query in queries:

        vector_results = search_vector_store(
            store,
            query,
            config.VECTOR_TOP_K,
        )

        keyword_results = search_keywords(
            keyword_retriever,
            query,
        )

        ranked_lists.append(vector_results)
        ranked_lists.append(keyword_results)

    return fuse_results(
        ranked_lists,
        config.HYBRID_TOP_K,
    )


# --------------------------------------------------
# 8. RECOVER PARENT DOCUMENTS
# --------------------------------------------------

def recover_parents(
    children: List[Document],
    parent_lookup: Dict[str, Document],
) -> List[Document]:

    parents: List[Document] = []
    seen_parent_ids = set()

    for child in children:
        parent_id = child.metadata.get("parent_id")

        if not parent_id:
            continue

        if parent_id in seen_parent_ids:
            continue

        parent = parent_lookup.get(parent_id)

        if parent is not None:
            parents.append(parent)
            seen_parent_ids.add(parent_id)

    return parents