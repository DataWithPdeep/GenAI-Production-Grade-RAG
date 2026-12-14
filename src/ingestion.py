
import logging
import re
from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


# ============================================================
# 1. LOAD SINGLE DOCUMENT
# ============================================================

def load_documents_from_folder(
    folder_path: str | Path
) -> List[Document]:

    folder = Path(folder_path)

    if not folder.exists() or not folder.is_dir():
        logger.warning("Invalid document folder: %s", folder)
        return []

    all_documents: List[Document] = []

    for file_path in sorted(folder.iterdir()):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            print(f"Loading: {file_path.name}")

            loaded_documents = load_document(file_path)

            print(
                f"Loaded: {file_path.name} "
                f"-> {len(loaded_documents)} documents"
            )

            all_documents.extend(loaded_documents)

        except Exception as error:
            logger.exception(
                "Could not load document: %s | %s",
                file_path.name,
                error
            )

    print("TOTAL DOCUMENTS:", len(all_documents))

    return all_documents


# ============================================================
# 2. LOAD ALL DOCUMENTS FROM FOLDER
# ============================================================

def load_documents_from_folder(
    folder_path: str | Path,
) -> List[Document]:
    """Load all supported documents from a folder."""

    folder = Path(folder_path)

    if not folder.exists():
        logger.warning(
            "Document folder does not exist: %s",
            folder,
        )
        return []

    if not folder.is_dir():
        logger.warning(
            "Provided path is not a directory: %s",
            folder,
        )
        return []

    all_documents: List[Document] = []

    for file_path in sorted(folder.iterdir()):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            loaded_documents = load_document(file_path)
            all_documents.extend(loaded_documents)

            logger.info(
                "Loaded %d document pages from %s",
                len(loaded_documents),
                file_path.name,
            )

        except Exception:
            logger.exception(
                "Could not load document: %s",
                file_path.name,
            )

    logger.info(
        "Total loaded document pages: %d from %s",
        len(all_documents),
        folder,
    )

    return all_documents


# ============================================================
# 3. CLEAN TEXT
# ============================================================

def clean_text(text: str) -> str:
    """Clean extracted document text."""

    if not text:
        return ""

    # Join words split by hyphen and newline.
    text = re.sub(
        r"(\w+)-\n(\w+)",
        r"\1\2",
        text,
    )

    # Remove repeated spaces.
    text = re.sub(r"[ \t]+", " ", text)

    # Normalize excessive newlines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# 4. ADD DOCUMENT METADATA
# ============================================================

def add_metadata(
    documents: List[Document],
    path: Path,
) -> List[Document]:
    """Attach source information to each document."""

    for document in documents:

        document.metadata["source"] = str(path)
        document.metadata["filename"] = path.name
        document.metadata["doc_type"] = path.suffix.lower()

        if "page" in document.metadata:
            document.metadata["page-number"] = (
                int(document.metadata["page"]) + 1
            )

    return documents


# ============================================================
# 5. GUESS DOCUMENT SECTION
# ============================================================

def guess_section(text: str) -> str:
    """Guess a section heading from document text."""

    for raw_line in text.split("\n")[:15]:

        line = raw_line.strip()

        if not (3 < len(line) <= 70):
            continue

        if line.endswith((".", ",", ";", ":")):
            continue

        looks_numbered = (
            re.match(
                r"^\d+(\.\d+)*[.)]?\s+\S",
                line,
            )
            is not None
        )

        if line.isupper() or line.istitle() or looks_numbered:
            return re.sub(
                r"^\d+(\.\d+)*[.)]?\s+",
                "",
                line,
            ).strip()

    return ""
