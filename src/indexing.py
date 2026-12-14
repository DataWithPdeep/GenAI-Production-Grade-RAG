
import json
import logging
import shutil

from typing import Dict, List, Tuple

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

import config

from llm_client import get_embedding_model
from src.chunking import split_documents


logger = logging.getLogger(__name__)


# --------------------------------------------------
# 1. DOCUMENTS TO DICTIONARIES
# --------------------------------------------------

def _documents_to_dicts(documents: List[Document]) -> List[dict]:
    """
    Convert LangChain Documents into JSON-friendly dictionaries.
    """

    return [
        {
            "page_content": doc.page_content,
            "metadata": doc.metadata,
        }
        for doc in documents
    ]


# --------------------------------------------------
# 2. DICTIONARIES TO DOCUMENTS
# --------------------------------------------------

def dicts_to_documents(items: List[dict]) -> List[Document]:
    """
    Convert dictionaries back into LangChain Documents.
    """

    return [
        Document(
            page_content=item["page_content"],
            metadata=item["metadata"],
        )
        for item in items
    ]


# --------------------------------------------------
# 3. SAVE DOCUMENT STORE
# --------------------------------------------------

def save_doc_store(
    parents: List[Document],
    children: List[Document],
) -> None:
    """
    Save parent and child chunks into JSON storage.
    """

    config.VECTORSTORE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "parents": _documents_to_dicts(parents),
        "children": _documents_to_dicts(children),
    }

    config.DOC_STORE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    config.DOC_STORE_PATH.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "Saved %d parents and %d children to %s",
        len(parents),
        len(children),
        config.DOC_STORE_PATH,
    )


# --------------------------------------------------
# 4. LOAD DOCUMENT STORE
# --------------------------------------------------

def load_doc_store() -> Tuple[List[Document], List[Document]]:
    """
    Load parent and child documents from JSON storage.
    """

    if not config.DOC_STORE_PATH.exists():
        return [], []

    payload = json.loads(
        config.DOC_STORE_PATH.read_text(encoding="utf-8")
    )

    parents = dicts_to_documents(
        payload.get("parents", [])
    )

    children = dicts_to_documents(
        payload.get("children", [])
    )

    return parents, children


# --------------------------------------------------
# 5. FAISS CLASS
# --------------------------------------------------

def _faiss_class():
    """
    Import FAISS only when required.
    """

    try:
        from langchain_community.vectorstores import FAISS

        return FAISS

    except ImportError as e:
        raise ImportError(
            "FAISS requires faiss-cpu and langchain-community. "
            "Run: pip install faiss-cpu langchain-community"
        ) from e


# --------------------------------------------------
# 6. CHECK VECTOR DATABASE CONFIGURATION
# --------------------------------------------------

def _check_vector_db() -> None:
    """
    Ensure that FAISS is selected.
    """

    if config.VECTOR_DB.lower() != "faiss":
        raise ValueError(
            f"Unsupported VECTOR_DB: {config.VECTOR_DB}. "
            "This project is configured for FAISS."
        )


# --------------------------------------------------
# 7. CREATE VECTOR STORE
# --------------------------------------------------

def create_vector_store(
    children: List[Document],
) -> VectorStore:
    """
    Embed child chunks and create a FAISS vector database.
    """

    _check_vector_db()

    if not children:
        raise ValueError(
            "There are no chunks to index. "
            "Add documents before building the index."
        )

    embeddings = get_embedding_model()

    FAISS = _faiss_class()

    store = FAISS.from_documents(
        children,
        embeddings,
    )

    config.FAISS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    store.save_local(
        str(config.FAISS_DIR)
    )

    logger.info(
        "FAISS vector database created successfully."
    )

    return store


# --------------------------------------------------
# 8. LOAD VECTOR STORE
# --------------------------------------------------

def load_vector_store() -> VectorStore:
    """
    Load an existing FAISS vector database.
    """

    _check_vector_db()

    faiss_index = config.FAISS_DIR / "index.faiss"

    if not faiss_index.exists():
        raise FileNotFoundError(
            "No FAISS index found. "
            "Build the vector database first."
        )

    embeddings = get_embedding_model()

    FAISS = _faiss_class()

    return FAISS.load_local(
        str(config.FAISS_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )


# --------------------------------------------------
# 9. BUILD INDEX
# --------------------------------------------------

def build_index(
    documents: List[Document],
) -> Dict[str, int]:
    """
    Build the complete index from scratch.

    Steps:
    1. Split documents.
    2. Generate parent and child chunks.
    3. Create FAISS vector store.
    4. Save document store.
    """

    if not documents:
        raise ValueError(
            "No documents available for indexing."
        )

    parents, children = split_documents(documents)

    if not children:
        raise ValueError(
            "Document splitting produced no child chunks."
        )

    clear_index()

    create_vector_store(children)

    save_doc_store(
        parents,
        children,
    )

    logger.info("Index built successfully.")

    return {
        "documents": len(documents),
        "parents": len(parents),
        "children": len(children),
    }


# --------------------------------------------------
# 10. UPDATE EXISTING INDEX
# --------------------------------------------------

def update_index(
    documents: List[Document],
) -> Dict[str, int]:
    """
    Add new documents without rebuilding the entire FAISS index.
    """

    _check_vector_db()

    if not documents:
        raise ValueError(
            "No new documents provided."
        )

    existing_parents, existing_children = load_doc_store()

    if not existing_children:
        return build_index(documents)

    new_parents, new_children = split_documents(documents)

    # Existing chunk IDs
    known_chunk_ids = {
        doc.metadata.get("chunk_id")
        for doc in existing_children
    }

    known_parent_ids = {
        doc.metadata.get("parent_id")
        for doc in existing_parents
    }

    # Remove duplicate child chunks
    children_to_add = [
        doc
        for doc in new_children
        if doc.metadata.get("chunk_id") not in known_chunk_ids
    ]

    # Remove duplicate parent documents
    parents_to_add = [
        doc
        for doc in new_parents
        if doc.metadata.get("parent_id") not in known_parent_ids
    ]

    if not children_to_add:
        return {
            "added_children": 0,
            "skipped_children": len(new_children),
        }

    # Load existing FAISS index
    store = load_vector_store()

    # Add new child documents
    store.add_documents(children_to_add)

    # Save updated FAISS index
    store.save_local(
        str(config.FAISS_DIR)
    )

    # Update parent-child document store
    save_doc_store(
        existing_parents + parents_to_add,
        existing_children + children_to_add,
    )

    logger.info(
        "Added %d new child chunks.",
        len(children_to_add),
    )

    return {
        "added_children": len(children_to_add),
        "skipped_children": len(new_children) - len(children_to_add),
    }


# --------------------------------------------------
# 11. CLEAR INDEX
# --------------------------------------------------

def clear_index() -> None:
    """
    Delete the existing FAISS index and document store.
    """

    _check_vector_db()

    if config.FAISS_DIR.exists():
        shutil.rmtree(config.FAISS_DIR)

    if config.DOC_STORE_PATH.exists():
        config.DOC_STORE_PATH.unlink()

    logger.info("FAISS index cleared successfully.")


# --------------------------------------------------
# 12. CHECK INDEX EXISTS
# --------------------------------------------------

def index_exists() -> bool:
    """
    Check whether a valid FAISS index and document store exist.
    """

    if config.VECTOR_DB.lower() != "faiss":
        return False

    faiss_index = config.FAISS_DIR / "index.faiss"

    return (
        faiss_index.exists()
        and config.DOC_STORE_PATH.exists()
    )


# --------------------------------------------------
# 13. INDEX SUMMARY
# --------------------------------------------------

def index_summary() -> Dict[str, object]:
    """
    Return summary of indexed documents.
    """

    parents, children = load_doc_store()

    filenames = sorted(
        {
            doc.metadata.get("filename", "?")
            for doc in parents
        }
    )

    return {
        "parents": len(parents),
        "children": len(children),
        "files": filenames,
    }
