import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

from src.schemas import RAGResponse, SourceCitation
from src.embeddings import get_embedding_model_name
from src.loaders import count_source_files
from src.vectorstore import (
    DEFAULT_DOCUMENTS_DIR,
    build_vectorstore,
    format_docs,
    get_chunk_count,
    get_retriever,
    load_vectorstore,
    vectorstore_exists,
)

load_dotenv()

DEFAULT_PROMPT_PATH = Path("prompts/rag_prompt.txt")
DEFAULT_CHAT_MODEL = "llama3.1:latest"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


def load_rag_prompt(prompt_path: str | Path = DEFAULT_PROMPT_PATH) -> PromptTemplate:
    path = Path(prompt_path)
    if not path.exists():
        raise FileNotFoundError(f"RAG prompt file not found: {path}")

    template_text = path.read_text(encoding="utf-8")
    return PromptTemplate(
        template=template_text,
        input_variables=["context", "chat_history", "question"],
    )


def get_llm() -> ChatOllama:
    model_name = os.getenv(
        "LLM_MODEL",
        os.getenv("OLLAMA_CHAT_MODEL", DEFAULT_CHAT_MODEL),
    ).strip()
    base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip()

    try:
        return ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=0,
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize Ollama model '{model_name}' at {base_url}. "
            "Make sure Ollama is running and the model is pulled."
        ) from e


def get_llm_display_name() -> str:
    model_name = os.getenv(
        "LLM_MODEL",
        os.getenv("OLLAMA_CHAT_MODEL", DEFAULT_CHAT_MODEL),
    ).strip()
    return f"Ollama / {model_name}"


def format_chat_history(messages: list[dict]) -> str:
    if not messages:
        return "No previous conversation."

    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = str(msg.get("content", "")).strip()
        if not content:
            continue

        label = "User" if role == "user" else "Assistant"
        lines.append(f"{label}: {content}")

    return "\n".join(lines) if lines else "No previous conversation."


def extract_sources(docs: list[Document]) -> list[SourceCitation]:
    citations: list[SourceCitation] = []
    seen: set[tuple[str, int | None]] = set()

    for doc in docs:
        file_name = (
            doc.metadata.get("filename")
            or doc.metadata.get("source")
            or "Unknown"
        )
        page = doc.metadata.get("page")

        key = (str(file_name), page)
        if key in seen:
            continue
        seen.add(key)

        preview = doc.page_content.strip().replace("\n", " ")
        if len(preview) > 160:
            preview = preview[:157] + "..."

        citations.append(
            SourceCitation(
                filename=str(file_name),
                page=page,
                preview=preview,
            )
        )

    return citations


def ask_question(
    question: str,
    chat_history: list[dict] | None = None,
    k: int | None = None,
) -> RAGResponse:
    """Run one conversational RAG turn and return an answer with sources."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Please enter a question.")

    history = chat_history or []

    # 1. Load knowledge base and retrieve relevant chunks
    try:
        vector_store = load_vectorstore()
        retriever = get_retriever(vector_store, k=k)
        retrieved_docs = retriever.invoke(cleaned_question)
    except FileNotFoundError:
        raise
    except Exception as e:
        raise RuntimeError("Retrieval failed. Try rebuilding the knowledge base.") from e

    # 2. Format context, history, and prompt
    context = format_docs(retrieved_docs)
    history_text = format_chat_history(history)
    prompt = load_rag_prompt()
    llm = get_llm()

    final_prompt = prompt.format(
        context=context,
        chat_history=history_text,
        question=cleaned_question,
    )

    # 3. Generate answer using local Ollama model
    try:
        result = llm.invoke(final_prompt)
        answer = result.content if hasattr(result, "content") else str(result)
    except Exception as e:
        message = str(e).lower()
        if "connection" in message or "refused" in message:
            raise ConnectionError(
                "Could not connect to Ollama. Make sure it is running at "
                f"{os.getenv('OLLAMA_BASE_URL', DEFAULT_OLLAMA_BASE_URL)}."
            ) from e
        raise RuntimeError(f"Failed to generate answer from Ollama: {e}") from e

    return RAGResponse(
        answer=str(answer).strip(),
        sources=extract_sources(retrieved_docs),
        num_chunks=len(retrieved_docs),
    )


def main() -> None:
    st.set_page_config(page_title="Local RAG Knowledge Assistant", page_icon="📚")
    st.title("Local RAG Knowledge Assistant")
    st.caption("Ask questions about your PDF and DOCX documents.")

    with st.sidebar:
        st.header("Knowledge base")
        uploaded_files = st.file_uploader(
            "Add documents",
            type=["pdf", "docx"],
            accept_multiple_files=True,
        )
        if st.button("Save uploaded documents", use_container_width=True):
            if not uploaded_files:
                st.warning("Choose at least one PDF or DOCX file first.")
            else:
                try:
                    DEFAULT_DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
                    for uploaded_file in uploaded_files:
                        destination = DEFAULT_DOCUMENTS_DIR / Path(uploaded_file.name).name
                        destination.write_bytes(uploaded_file.getvalue())
                except OSError as exc:
                    st.error(f"Could not save uploaded documents: {exc}")
                else:
                    st.success(f"Saved {len(uploaded_files)} document(s).")

        st.write(f"Documents: {count_source_files(str(DEFAULT_DOCUMENTS_DIR))}")
        if st.button("Build knowledge base", type="primary", use_container_width=True):
            try:
                with st.spinner("Building the knowledge base..."):
                    _, num_files, num_chunks = build_vectorstore()
            except Exception as exc:
                st.error(f"Could not build the knowledge base: {exc}")
            else:
                st.success(f"Indexed {num_files} document(s) into {num_chunks} chunks.")

        if vectorstore_exists():
            st.caption(f"Indexed chunks: {get_chunk_count()}")
        else:
            st.info("Build the knowledge base before asking a question.")
        st.caption(f"Chat model: {get_llm_display_name()}")
        st.caption(f"Embedding model: Ollama / {get_embedding_model_name()}")

        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources"):
                    for citation in message["sources"]:
                        location = citation.filename
                        if citation.page is not None:
                            location += f" (page {citation.page})"
                        st.markdown(f"**{location}**")
                        if citation.preview:
                            st.caption(citation.preview)

    question = st.chat_input("Ask a question about your documents")
    if question:
        if not vectorstore_exists():
            st.error("Build the knowledge base before asking a question.")
            return

        history = st.session_state.messages.copy()
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching your documents and generating an answer..."):
                try:
                    response = ask_question(question, chat_history=history)
                except Exception as exc:
                    st.error(f"Could not answer the question: {exc}")
                else:
                    st.markdown(response.answer)
                    source_data = [
                        {
                            "filename": citation.filename,
                            "page": citation.page,
                            "preview": citation.preview,
                        }
                        for citation in response.sources
                    ]
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response.answer,
                            "sources": source_data,
                        }
                    )
                    if response.sources:
                        with st.expander("Sources"):
                            for citation in response.sources:
                                location = citation.filename
                                if citation.page is not None:
                                    location += f" (page {citation.page})"
                                st.markdown(f"**{location}**")
                                if citation.preview:
                                    st.caption(citation.preview)


if __name__ == "__main__":
    main()