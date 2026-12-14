
import os
import logging
import traceback

import streamlit as st
from dotenv import load_dotenv

# ---------------------------------------------------------
# Load environment variables
# ---------------------------------------------------------

load_dotenv()

# ---------------------------------------------------------
# Read Groq API Key
# Priority: Streamlit Secrets -> Local .env
# ---------------------------------------------------------

try:
    GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    GROQ_API_KEY = ""

GROQ_API_KEY = GROQ_API_KEY or os.getenv("GROQ_API_KEY", "")

# Make API key available to config.py and other modules
if GROQ_API_KEY:
    os.environ["GROQ_API_KEY"] = GROQ_API_KEY

# ---------------------------------------------------------
# Imports
# ---------------------------------------------------------

import config

from src.indexing import (
    build_index,
    clear_index,
    index_exists,
    index_summary,
    update_index,
)

from src.ingestion import (
    SUPPORTED_EXTENSIONS,
    load_documents_from_folder,
)

from src.memory import (
    add_exchange,
    clear_memory,
    create_memory,
)

from src.rag_pipeline import (
    answer_question,
    load_pipeline,
)

from src.reranking import reranker_status


# ---------------------------------------------------------
# Logging
# ---------------------------------------------------------

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s %(name)s: %(message)s",
)

logging.getLogger("src").setLevel(logging.INFO)


# ---------------------------------------------------------
# Streamlit Configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Advanced RAG Assistant",
    page_icon="📚",
    layout="wide",
)


# ---------------------------------------------------------
# Session State
# ---------------------------------------------------------

def init_session_state() -> None:

    if "memory" not in st.session_state:
        st.session_state.memory = create_memory()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None


# ---------------------------------------------------------
# Load RAG Pipeline
# ---------------------------------------------------------

def get_pipeline():

    if st.session_state.pipeline is None:

        try:
            with st.spinner("Loading the index..."):
                st.session_state.pipeline = load_pipeline()

        except Exception as error:
            st.error(f"Could not load the index: {error}")
            logging.exception("Pipeline loading failed")
            return None

    return st.session_state.pipeline


# ---------------------------------------------------------
# Save Uploaded Files
# ---------------------------------------------------------

def save_uploaded_files(uploaded_files) -> list:

    config.DOCUMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    saved_paths = []

    for uploaded_file in uploaded_files:

        destination = (
            config.DOCUMENTS_DIR / uploaded_file.name
        )

        destination.write_bytes(
            uploaded_file.getbuffer()
        )

        saved_paths.append(destination)

    return saved_paths


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

def render_sidebar() -> bool:

    with st.sidebar:

        st.header("⚙️ Configuration")

        options = ["faiss", "pinecone"]

        chosen_db = st.selectbox(
            "Vector database",
            options,
            index=(
                options.index(config.VECTOR_DB)
                if config.VECTOR_DB in options
                else 0
            ),
            help="FAISS runs locally. Pinecone needs an API key.",
        )

        if chosen_db != config.VECTOR_DB:

            config.VECTOR_DB = chosen_db
            st.session_state.pipeline = None

        for name, value in config.describe_settings().items():

            st.caption(f"**{name}:** {value}")

        st.caption(
            f"**Reranker:** {reranker_status()}"
        )

        st.divider()

        render_document_management()

        st.divider()

        st.header("💬 Chat controls")

        if st.button(
            "Clear conversation",
            width="stretch",
        ):

            clear_memory(st.session_state.memory)

            st.session_state.messages = []

            st.rerun()

        show_debug = st.toggle(
            "Show Retrieval Details",
            value=False,
            help="See retrieval, reranking and final context details.",
        )

    return show_debug


# ---------------------------------------------------------
# Document Management
# ---------------------------------------------------------

def render_document_management() -> None:

    st.header("📄 Documents")

    if index_exists():

        summary = index_summary()

        st.success(
            f"Index ready: {summary['children']} child chunks "
            f"from {len(summary['files'])} file(s)."
        )

        with st.expander("Indexed files"):

            for filename in summary["files"]:
                st.write(f"- {filename}")

    else:

        st.info(
            "No index yet. Build one to start asking questions."
        )

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=[
            extension.lstrip(".")
            for extension in sorted(SUPPORTED_EXTENSIONS)
        ],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button(
        "Save uploaded files",
        width="stretch",
    ):

        saved = save_uploaded_files(uploaded_files)

        st.success(
            f"Saved {len(saved)} file(s) to data/documents."
        )

    if st.button(
        "🔨 Build Vector DB",
        width="stretch",
    ):

        run_build()

    if st.button(
        "➕ Update Vector DB",
        width="stretch",
    ):

        run_update()

    if st.button(
        "🗑️ Clear / Rebuild",
        width="stretch",
    ):

        clear_index()

        st.session_state.pipeline = None

        st.success(
            "Index cleared. Click 'Build Vector DB' to start again."
        )


# ---------------------------------------------------------
# Build Index / Test Documents
# ---------------------------------------------------------

def run_build() -> None:

    from src.ingestion import load_document

    folder = config.DOCUMENTS_DIR

    if not folder.exists():

        st.error("Documents folder does not exist.")
        return

    st.write(
        "Supported extensions:",
        SUPPORTED_EXTENSIONS,
    )

    for file_path in folder.iterdir():

        if not file_path.is_file():
            continue

        st.write(f"Testing: {file_path.name}")

        try:

            docs = load_document(file_path)

            st.success(
                f"Success: {file_path.name} | "
                f"Documents: {len(docs)}"
            )

        except Exception as error:

            st.error(
                f"Failed: {file_path.name} | "
                f"{type(error).__name__}: {error}"
            )

            logging.exception(
                "Document loading test failed"
            )


# ---------------------------------------------------------
# Update Index
# ---------------------------------------------------------

def run_update() -> None:

    try:

        with st.spinner(
            "Adding new documents to the index..."
        ):

            documents = load_documents_from_folder(
                config.DOCUMENTS_DIR
            )

            stats = update_index(documents)

        st.session_state.pipeline = None

        if "added_children" in stats:

            st.success(
                f"Added {stats['added_children']} new chunks "
                f"(skipped {stats['skipped_children']} already indexed)."
            )

        else:

            st.success(
                f"Built a new index with {stats['children']} chunks."
            )

    except Exception as error:

        st.error(f"Update failed: {error}")

        logging.exception("Index update failed")


# ---------------------------------------------------------
# Debug Panel
# ---------------------------------------------------------

def render_debug_panel(debug: dict) -> None:

    with st.expander(
        "🔍 Retrieval details",
        expanded=False,
    ):

        st.markdown("**1. Original query**")

        st.write(debug["original_query"])

        st.markdown(
            "**2. Generated queries (multi-query retrieval)**"
        )

        for query in debug["generated_queries"]:
            st.write(f"- {query}")

        st.markdown(
            f"**3. Retrieved candidates after hybrid search "
            f"({len(debug['retrieved'])} chunks)**"
        )

        show_chunks(debug["retrieved"])

        st.markdown(
            f"**4. After cross-encoder reranking "
            f"({len(debug['reranked'])} chunks)**"
        )

        show_chunks(debug["reranked"])

        st.markdown(
            f"**5. Final context sent to the LLM "
            f"({len(debug['final_context'])} chunks)**"
        )

        show_chunks(debug["final_context"])


# ---------------------------------------------------------
# Show Retrieved Chunks
# ---------------------------------------------------------

def show_chunks(
    chunks: list,
    limit: int = 5,
) -> None:

    if not chunks:

        st.caption("_(none)_")
        return

    for number, chunk in enumerate(
        chunks[:limit],
        start=1,
    ):

        score = (
            f" · score {chunk['score']}"
            if chunk["score"] is not None
            else ""
        )

        st.caption(
            f"{number}. **{chunk['source']}**{score}"
        )

        st.text(
            chunk["preview"][:300]
        )

    if len(chunks) > limit:

        st.caption(
            f"_...and {len(chunks) - limit} more_"
        )


# ---------------------------------------------------------
# Show Sources
# ---------------------------------------------------------

def render_sources(sources: list) -> None:

    if not sources:
        return

    lines = [
        f"{number}. {source}"
        for number, source in enumerate(
            sources,
            start=1,
        )
    ]

    st.markdown(
        "**Sources:**\n\n" + "\n".join(lines)
    )


# ---------------------------------------------------------
# Main Application
# ---------------------------------------------------------

def main() -> None:

    init_session_state()

    st.title("📚 Advanced RAG Assistant")

    st.caption(
        "Hybrid retrieval · Multi-query · Parent-child chunks · "
        "Cross-encoder reranking · Context refinement"
    )

    show_debug = render_sidebar()

    # -----------------------------------------------------
    # Check Groq API Key
    # -----------------------------------------------------

    if not GROQ_API_KEY:

        st.error(
            "Groq API key not found. "
            "Please configure GROQ_API_KEY in Streamlit Cloud Secrets."
        )

        st.stop()

    # -----------------------------------------------------
    # Check Vector Index
    # -----------------------------------------------------

    if not index_exists():

        st.info(
            "Nothing is indexed yet. Use **Build Vector DB** "
            "in the sidebar to index the sample TechNova documents "
            "or upload your own documents first."
        )

        return

    # -----------------------------------------------------
    # Display Chat History
    # -----------------------------------------------------

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                render_sources(
                    message.get("sources", [])
                )

                if show_debug and message.get("debug"):

                    render_debug_panel(
                        message["debug"]
                    )

    # -----------------------------------------------------
    # User Question
    # -----------------------------------------------------

    question = st.chat_input(
        "Ask a question about your documents..."
    )

    if not question:
        return

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # -----------------------------------------------------
    # Load Pipeline
    # -----------------------------------------------------

    pipeline = get_pipeline()

    if pipeline is None:
        return

    # -----------------------------------------------------
    # Generate Answer
    # -----------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and writing an answer..."
        ):

            try:

                result = answer_question(
                    question,
                    pipeline,
                    st.session_state.memory,
                )

            except Exception as error:

                st.error(
                    f"Something went wrong: {error}"
                )

                with st.expander(
                    "Show full error traceback",
                    expanded=True,
                ):

                    st.code(
                        traceback.format_exc(),
                        language="python",
                    )

                logging.exception(
                    "Answer question failed"
                )

                return

        st.markdown(
            result["answer"]
        )

        render_sources(
            result["sources"]
        )

        if show_debug:

            render_debug_panel(
                result["debug"]
            )

    # -----------------------------------------------------
    # Save Conversation
    # -----------------------------------------------------

    add_exchange(
        st.session_state.memory,
        question,
        result["answer"],
    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "debug": result["debug"],
        }
    )


# ---------------------------------------------------------
# Run Application
# ---------------------------------------------------------

if __name__ == "__main__":
    main()
