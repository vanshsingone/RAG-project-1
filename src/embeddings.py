import os

from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings

load_dotenv()

DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


def get_embedding_model(model_name: str | None = None) -> OllamaEmbeddings:
    selected_model = model_name or os.getenv(
        "EMBEDDING_MODEL",
        DEFAULT_EMBEDDING_MODEL,
    )
    selected_model = selected_model.strip()
    base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip()

    try:
        embeddings = OllamaEmbeddings(model=selected_model, base_url=base_url)
    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize Ollama embeddings model '{selected_model}' "
            f"at {base_url}. Pull it with 'ollama pull {selected_model}'."
        ) from e

    return embeddings


def get_embedding_model_name():
    return os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
