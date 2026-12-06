"""
FAISS vector store helpers.

This module handles the knowledge-base lifecycle:

    Documents → Split → Embed → Create FAISS index → Save locally

It can also load an existing index from disk and rebuild it from scratch.
"""

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from src.embeddings import get_embedding_model
from src.loaders import load_documents, split_documents

load_dotenv()

DEFAULT_VECTORSTORE_DIR = Path("data/vectorstore")
DEFAULT_DOCUMENTS_DIR = Path("data/documents")
INDEX_NAME = "index"

def vectorstore_exists(persistent_directory: str | Path = DEFAULT_VECTORSTORE_DIR) -> bool:
   folder = Path(persistent_directory)

   return (folder / f"{INDEX_NAME}.faiss").exists() and (folder / f"{INDEX_NAME}.pkl").exists()

def build_vectorstore(
      documents_dir: str | Path = DEFAULT_DOCUMENTS_DIR,
      persistent_directory: str | Path = DEFAULT_VECTORSTORE_DIR,
      chunk_size: int | None = None,
      chunk_overlap: int | None = None,
) -> tuple[FAISS, int, int] :

   selected_chunk_size = chunk_size or int(os.getenv("CHUNK_SIZE", 1000))
   selected_chunk_overlap = chunk_overlap or int(os.getenv("CHUNK_OVERLAP", 150))

   # 1. Load documents from the specified directory
   documents = load_documents(str(documents_dir))
   
   num_files = len({doc.metadata.get("filename") for doc in documents})

   # 2. Split documents into chunks
   chunks = split_documents(documents, chunk_size=selected_chunk_size, chunk_overlap=selected_chunk_overlap)

   try:
        # 3. Create embeddings for the chunks and store them in a FAISS vectorstore
        embedding_model = get_embedding_model()
        vectorstore = FAISS.from_documents(chunks, embedding_model)
   except Exception as e:
        raise RuntimeError(f"Failed to create FAISS vectorstore: {e}")
    
     # 4. Save the vectorstore to disk
   persistent_directory = Path(persistent_directory)
   persistent_directory.mkdir(parents=True, exist_ok=True)
   vectorstore.save_local(str(persistent_directory), index_name=INDEX_NAME)

   return vectorstore, num_files, len(chunks)

def load_vectorstore(persistent_directory: str | Path = DEFAULT_VECTORSTORE_DIR) -> FAISS:
    if not vectorstore_exists(persistent_directory):
        raise FileNotFoundError(f"Vectorstore not found in '{persistent_directory}'. Please build the vectorstore first.")

    try:
        embedding_model = get_embedding_model()

        vectorstore = FAISS.load_local(
            str(persistent_directory),
            embedding_model,
            index_name=INDEX_NAME,
            allow_dangerous_deserialization=True,
        )

    except FileNotFoundError :
        raise
    except Exception as e:
        raise RuntimeError(f"Failed to load FAISS vectorstore from '{persistent_directory}': {e}")

    return vectorstore

def rebuild_vectorstore(
      documents_dir: str | Path = DEFAULT_DOCUMENTS_DIR,
      persistent_directory: str | Path = DEFAULT_VECTORSTORE_DIR,
     
) :

    clear_vectorstore(persistent_directory)
    return build_vectorstore(documents_dir, persistent_directory)

def clear_vectorstore(persistent_directory: str | Path = DEFAULT_VECTORSTORE_DIR) -> None:
    folder = Path(persistent_directory)
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)


def get_retriever(
        vectorstore: FAISS,
        k: int | None = None,
):
    selected_k = k if k is not None else int(os.getenv("TOP_K", "4"))
    return vectorstore.as_retriever(search_kwargs={"k": selected_k})

def get_chunk_count(persistent_directory: str | Path = DEFAULT_VECTORSTORE_DIR) -> int:
    if not vectorstore_exists(persistent_directory):
        return 0

    try:
        vectorstore = load_vectorstore(persistent_directory)
        return int(vectorstore.index.ntotal)
    except Exception :
        return 0


def format_docs(docs: list[Document]) -> str:
    if not docs:
        return "No relevant context was retrieved from the knowledge base."

    parts = []

    for i, doc in enumerate(docs, start = 1):
        filename = doc.metadata.get("filename") or doc.metadata.get("source", "Unknown source")

        page = doc.metadata.get("page")
        location = f"{filename}"
        if page is not None:
            location = f"{filename} (Page {page})"
        parts.append(f"[source {i} : {location}]\n{doc.page_content}")

    return "\n\n".join(parts)