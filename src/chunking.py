
from typing import Dict, List, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from src.ingestion import guess_section


# ============================================================
# 1. CREATE TEXT SPLITTER
# ============================================================

def make_splitter(
    chunk_size: int,
    chunk_overlap: int
) -> RecursiveCharacterTextSplitter:
    """
    Create a recursive character text splitter.

    Splitting priority:
    1. Paragraph
    2. New line
    3. Sentence
    4. Comma / Semicolon
    5. Space
    6. Character
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size"
        )

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            "! ",
            "? ",
            ", ",
            "; ",
            " ",
            ""
        ],
        length_function=len,
        is_separator_regex=False
    )


# ============================================================
# 2. SPLIT DOCUMENTS INTO PARENT AND CHILD CHUNKS
# ============================================================

def split_documents(
    documents: List[Document]
) -> Tuple[List[Document], List[Document]]:
    """
    Split documents into large parent chunks and small child chunks.

    Parent chunks:
        Used to provide context to the LLM.

    Child chunks:
        Used for embedding and vector database retrieval.

    Every child contains:
        parent_id
        chunk_id
        filename
        section
    """

    if not documents:
        return [], []

    # Create parent splitter
    parent_splitter = make_splitter(
        config.PARENT_CHUNK_SIZE,
        config.PARENT_CHUNK_OVERLAP
    )

    # Create child splitter
    child_splitter = make_splitter(
        config.CHILD_CHUNK_SIZE,
        config.CHILD_CHUNK_OVERLAP
    )

    parents: List[Document] = []
    children: List[Document] = []

    # Maintain separate numbering for each file
    parents_per_file: Dict[str, int] = {}

    # Process every document
    for document in documents:

        if not document.page_content.strip():
            continue

        # Extract filename
        filename = document.metadata.get(
            "filename",
            document.metadata.get("source", "unknown")
        )

        # Split original document into parent chunks
        parent_texts = parent_splitter.split_text(
            document.page_content
        )

        for parent_text in parent_texts:

            # Generate parent ID
            parent_number = parents_per_file.get(filename, 0)

            parent_id = f"{filename}::{parent_number}"

            parents_per_file[filename] = parent_number + 1

            # Create parent metadata
            parent_metadata = dict(document.metadata)

            parent_metadata.update({
                "filename": filename,
                "parent_id": parent_id,
                "section": guess_section(parent_text)
            })

            # Create parent Document
            parent_document = Document(
                page_content=parent_text,
                metadata=parent_metadata
            )

            parents.append(parent_document)

            # Split parent into smaller child chunks
            child_texts = child_splitter.split_text(
                parent_text
            )

            for child_index, child_text in enumerate(child_texts):

                # Create child metadata
                child_metadata = dict(parent_metadata)

                child_metadata.update({
                    "parent_id": parent_id,
                    "chunk_id": f"{parent_id}::{child_index}"
                })

                # Create child Document
                child_document = Document(
                    page_content=child_text,
                    metadata=child_metadata
                )

                children.append(child_document)

    return parents, children


# ============================================================
# 3. BUILD PARENT LOOKUP
# ============================================================

def build_parent_lookup(
    parents: List[Document]
) -> Dict[str, Document]:
    """
    Build a dictionary for retrieving parent documents.

    Example:
        {
            "document.pdf::0": Document(...),
            "document.pdf::1": Document(...)
        }

    Time complexity:
        O(n) for building the dictionary.
        O(1) average for lookup.
    """

    parent_lookup: Dict[str, Document] = {}

    for parent in parents:

        parent_id = parent.metadata.get("parent_id")

        if not parent_id:
            continue

        parent_lookup[parent_id] = parent

    return parent_lookup


# ============================================================
# 4. RETRIEVE PARENTS USING CHILD CHUNKS
# ============================================================

def retrieve_parent_documents(
    retrieved_children: List[Document],
    parent_lookup: Dict[str, Document]
) -> List[Document]:
    """
    Retrieve parent documents using retrieved child chunks.

    Steps:
        1. Get parent_id from each child.
        2. Find matching parent in lookup dictionary.
        3. Remove duplicate parents.
        4. Return parent documents.
    """

    retrieved_parents: List[Document] = []

    seen_parent_ids = set()

    for child in retrieved_children:

        parent_id = child.metadata.get("parent_id")

        if not parent_id:
            continue

        if parent_id in seen_parent_ids:
            continue

        parent_document = parent_lookup.get(parent_id)

        if parent_document is not None:

            retrieved_parents.append(parent_document)

            seen_parent_ids.add(parent_id)

    return retrieved_parents


# ============================================================
# 5. GET CHUNKING STATISTICS
# ============================================================

def get_chunking_stats(
    parents: List[Document],
    children: List[Document]
) -> Dict[str, int]:
    """
    Return basic chunking statistics.
    """

    return {
        "total_parents": len(parents),
        "total_children": len(children),
        "average_children_per_parent": (
            round(len(children) / len(parents))
            if parents else 0
        )
    }

