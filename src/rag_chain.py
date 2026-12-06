import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

from src.schemas import RAGResponse, SourceCitation
from src.vectorstore import format_docs, get_retriever, load_vector_store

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
        file_name = doc.metadata.get("file_name") or doc.metadata.get("source") or "Unknown"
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
                file_name=str(file_name),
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
        vector_store = load_vector_store()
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
                "Could not connect to Ollama. Make sure Ollama is running on localhost:11434."
            ) from e
        raise RuntimeError(f"Failed to generate answer from Ollama: {e}") from e

    return RAGResponse(
        answer=str(answer).strip(),
        sources=extract_sources(retrieved_docs),
        num_chunks=len(retrieved_docs),
    )