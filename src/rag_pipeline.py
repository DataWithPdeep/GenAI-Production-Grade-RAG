
import logging
from typing import Dict, List
from langchain_core.documents import Document
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from llm_client import get_chat_model
from src.chunking import build_parent_lookup
from src.indexing import load_doc_store, load_vector_store
from src.memory import format_history, get_recent_messages
from src.refinement import describe_source, refine_context
from src.reranking import rerank_documents
from src.retrieval import (
    build_keyword_retriever,
    generate_query_variants,
    hybrid_retrieve,
    recover_parents,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 1. ANSWER PROMPT
# --------------------------------------------------

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant answering questions about "
            "internal company documents.\n\n"
            "Rules:\n"
            "- Answer ONLY using the context below.\n"
            "- If the context does not contain the answer, say so plainly "
            "instead of guessing.\n"
            "- Mention the source numbers you used, like [1] or [2].\n"
            "- Keep the answer clear and concise.\n\n"
            "Context:\n{context}",
        ),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}"),
    ]
)


# --------------------------------------------------
# 2. LOAD PIPELINE
# --------------------------------------------------

def load_pipeline() -> Dict[str, object]:
    """
    Load everything the pipeline needs to answer questions.

    Returns:
        vector_store:
            FAISS or Pinecone vector store.

        keyword_retriever:
            BM25 keyword retriever.

        parent_lookup:
            parent_id -> parent Document.
    """

    parents, children = load_doc_store()

    if not children:
        raise FileNotFoundError(
            "No indexed documents found. Build the vector database first."
        )

    vector_store = load_vector_store()

    keyword_retriever = build_keyword_retriever(children)

    parent_lookup = build_parent_lookup(parents)

    return {
        "vector_store": vector_store,
        "keyword_retriever": keyword_retriever,
        "parent_lookup": parent_lookup,
    }


# --------------------------------------------------
# 3. ANSWER QUESTION
# --------------------------------------------------

def answer_question(
    question: str,
    pipeline: Dict[str, object],
    memory: InMemoryChatMessageHistory,
) -> Dict[str, object]:
    """
    Run one question through the complete Advanced RAG pipeline.
    """

    if not question or not question.strip():
        raise ValueError("Please type a question first.")

    # Step 1: Get conversation history
    history_text = format_history(memory)

    # Step 2: Generate query variants
    queries = generate_query_variants(question, history_text)

    # Step 3: Hybrid retrieval
    candidate_children = hybrid_retrieve(
        queries,
        pipeline["vector_store"],
        pipeline["keyword_retriever"],
    )

    if not candidate_children:
        return {
            "answer": (
                "I could not find anything related to that "
                "in the indexed documents."
            ),
            "sources": [],
            "debug": {
                "original_query": question,
                "generated_queries": queries,
                "retrieved": [],
                "reranked": [],
                "final_context": [],
            },
        }

    # Step 4: Recover parent documents
    candidate_parents = recover_parents(
        candidate_children,
        pipeline["parent_lookup"],
    )

    for i, item in enumerate(candidate_parents):
        logger.warning(
            "PARENT ITEM %s | TYPE=%s | IS_DOCUMENT=%s",
            i,
            type(item).__name__,
            isinstance(item, Document)
        )
    if not candidate_parents:
        return {
            "answer": (
                "Relevant child chunks were found, but their "
                "parent documents could not be recovered."
            ),
            "sources": [],
            "debug": {
                "original_query": question,
                "generated_queries": queries,
                "retrieved": summarize_documents(candidate_children),
                "reranked": [],
                "final_context": [],
            },
        }

    logger.warning(
        "Candidate parents types: %s",
        [type(item).__name__ for item in candidate_parents]
    )

    for i, item in enumerate(candidate_parents):
        logger.warning(
            "PARENT ITEM %s | TYPE=%s | VALUE=%s",
            i,
            type(item).__name__,
            repr(item)[:200]
        )
    # Step 5: Reranking
    reranked_documents = rerank_documents(
        query=question,
        documents=candidate_parents,
        top_k=5
    )
    logger.warning(
            "Reranked document types: %s",
            [type(item).__name__ for item in reranked_documents]
        )
    for i, item in enumerate(reranked_documents):
        logger.warning(
            "RERANKED ITEM %s | TYPE=%s | IS_DOCUMENT=%s",
            i,
            type(item).__name__,
            isinstance(item, Document)
        )
    if not reranked_documents:
        return {
            "answer": "No relevant documents remained after reranking.",
            "sources": [],
            "debug": {
                "original_query": question,
                "generated_queries": queries,
                "retrieved": summarize_documents(candidate_children),
                "reranked": [],
                "final_context": [],
            },
        }
    logger.warning("RERANKED TYPE: %s", type(reranked_documents).__name__)

    for i, item in enumerate(reranked_documents):
        logger.warning(
            "RERANKED ITEM %s TYPE: %s VALUE: %s",
            i,
            type(item).__name__,
            repr(item)[:200]
        )
    logger.warning("RERANKED TYPE: %s", type(reranked_documents).__name__)

    for i, item in enumerate(reranked_documents):
        logger.warning(
            "RERANKED ITEM %s TYPE: %s VALUE: %s",
            i,
            type(item).__name__,
            repr(item)[:200]
        )
    # Step 6: Context refinement
    selected, content_text = refine_context(reranked_documents)

    if not selected or not content_text.strip():
        return {
            "answer": "No usable context was found for answering.",
            "sources": [],
            "debug": {
                "original_query": question,
                "generated_queries": queries,
                "retrieved": summarize_documents(candidate_children),
                "reranked": summarize_documents(reranked_documents),
                "final_context": [],
            },
        }

    # Step 7: Generate final answer
    answer = generate_answer(
        question,
        content_text,
        memory,
    )

    # Step 8: Prepare source citations
    sources = [
        describe_source(document)
        for document in selected
    ]

    return {
        "answer": answer,
        "sources": sources,
        "debug": {
            "original_query": question,
            "generated_queries": queries,
            "retrieved": summarize_documents(candidate_children),
            "reranked": summarize_documents(reranked_documents),
            "final_context": summarize_documents(selected),
        },
    }


# --------------------------------------------------
# 4. GENERATE ANSWER
# --------------------------------------------------

def generate_answer(
    question: str,
    context_text: str,
    memory: InMemoryChatMessageHistory,
) -> str:
    """
    Generate an answer using the LLM and retrieved context.
    """

    chain = (
        ANSWER_PROMPT
        | get_chat_model()
        | StrOutputParser()
    )

    try:
        return chain.invoke(
            {
                "question": question,
                "context": context_text,
                "history": get_recent_messages(memory),
            }
        )

    except Exception:
        logger.exception("Answer generation failed.")

        return (
            "Sorry, the OpenAI request failed. "
            "Please check your API key, internet connection, "
            "and usage limits."
        )


# --------------------------------------------------
# 5. SUMMARIZE DOCUMENTS
# --------------------------------------------------

def summarize_documents(
    documents: List[Document],
    preview_chars: int = 300,
) -> List[dict]:
    """
    Prepare documents for the retrieval debug panel.
    """

    summaries = []

    for document in documents:

        score = document.metadata.get("rerank_score")

        summaries.append(
            {
                "source": describe_source(document),

                "score": (
                    round(score, 3)
                    if isinstance(score, (int, float))
                    else None
                ),

                "preview": (
                    document.page_content[:preview_chars].strip()
                ),
            }
        )

    return summaries
