import logging 
from typing import List, Tuple
from langchain_core.documents import Document

import config


logger = logging.getLogger(__name__)


def describe_source(document: Document) -> str:
    metadata = document.metadata or {}

    filename = metadata.get("filename", "unknown file")
    page_number = metadata.get("page_number")
    section_value = metadata.get("section")

    if page_number is not None:
        return f"{filename} - Page {page_number}"

    if section_value:
        return f"{filename} - Section: {section_value}"

    return str(filename)

def drop_irrelevant(documents: List[Document]) -> List[Document]:
    logger.warning(
        "Input document types: %s",
        [type(item).__name__ for item in documents]
    )

    # Keep only valid LangChain Document objects
    valid_documents = [
        item for item in documents
        if isinstance(item, Document)
    ]

    logger.warning(
        "Valid Document count: %s",
        len(valid_documents)
    )

    relevant = [
        document
        for document in valid_documents
        if document.metadata.get("rerank_score", 0.0)
        >= config.MIN_RERANK_SCORE
    ]

    if not relevant and valid_documents:
        logger.warning(
            "No document passed threshold. Keeping best available document."
        )
        return valid_documents[:1]

    return relevant


    

def apply_context_bedget(documents: List[Document]) -> List[Document]:
    """
    Keep adding documents until the character budget runs out.
    """

    selected: List[Document] = []
    used_characters = 0

    for document in documents:

        # Skip invalid items
        if not isinstance(document, Document):
            continue

        length = len(document.page_content)

        if used_characters + length > config.MAX_CONTEXT_CHARS:
            continue

        selected.append(document)
        used_characters += length

    # Keep a trimmed version if the first document exceeds the budget
    if not selected and documents:
        first_document = next(
            (item for item in documents if isinstance(item, Document)),
            None
        )

        if first_document is not None:
            trimmed = Document(
                page_content=first_document.page_content[
                    :config.MAX_CONTEXT_CHARS
                ],
                metadata=first_document.metadata.copy()
            )
            selected.append(trimmed)

    return selected

def format_context(documents: List[Document]) -> str:
     """
    Turn the selected documents into the single text block the LLM reads.

    Each chunk is numbered and labelled with its source. That numbering is
    what lets the prompt say "cite the source numbers you used".

    Args:
        documents: The final selected documents.

    Returns:
        A formatted string, for example:

            [1] Source: handbook.pdf - Page 2
            Employees receive 24 days of annual leave...

            [2] Source: support_policy.txt - Section: Refunds
            Refunds are issued within 30 days...
    """
     logger.warning(
             "Refine context input types: %s",
             [type(item).__name__ for item in documents]
         )
     for i, item in enumerate(documents):
        logger.warning(
            "REFINE ITEM %s | TYPE=%s | VALUE=%s",
            i,
            type(item).__name__,
            repr(item)[:200]
        )
     block = []
     for number , document in enumerate(documents, start=1):
         block.append(
             f"[{number}] Source: {describe_source(document)}\n{document.page_content}"
         )
     return "\n\n".join(block)

    

def refine_context(documents: List[Document]) -> Tuple[List[Document], str]:
    """
    Run the full refinement step: filter, budget, then format.

    This is the single function the pipeline calls. Keeping the three smaller
    steps separate makes each one easy to read, test and explain.

    Args:
        documents: Reranked documents.

    Returns:
        A tuple `(selected_documents, context_text)` where `context_text` is
        ready to drop straight into the prompt.
    """
    relevant = drop_irrelevant(documents)
    selected = apply_context_bedget(relevant)
    return selected, format_context(selected)

 