import os

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

DEFAULT_EMBEDDING_MODEL =  "text-embedding-3-small"

def get_embedding_model(model_name: str | None = None) -> OpenAIEmbeddings:
    api_key = os.getenv("OPENAI_API_KEY","").strip()

    if not api_key:
        raise ValueError("OpenAI API key is not set. Please set the OPENAI_API_KEY environment variable.")

    selected_model = model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

    try:
        embeddings = OpenAIEmbeddings(model=selected_model, api_key=api_key)
    except Exception as e:
        raise RuntimeError(f"Failed to initialize OpenAI embeddings with model '{selected_model}': {e}")

    return embeddings

def get_embedding_model_name():
    return os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
