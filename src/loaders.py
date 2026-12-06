from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}

def load_documents(folder_path: str) -> list[Document]:
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"The folder '{folder_path}' does not exist.")

    files = [
        path
        for path in sorted(folder.iterdir())
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not files:
        raise ValueError(f"No supported files found in the folder  please upload files in pdf or docx format: '{folder_path}'.")

    documents: list[Document] = []

    for file_path in files:
       loaded =  _load_single_document(file_path)
       documents.extend(loaded)

    documents = [doc for doc in documents if doc.page_content and doc.page_content.strip()]

    if not documents:
        raise ValueError(f"No valid documents found in the folder '{folder_path}'.")

    return documents


def _load_single_document(file_path: str | Path) -> list[Document]:
    file_path = Path(file_path)

    try:
        if file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))
            docs = loader.load()
        elif file_path.suffix.lower() == ".docx":
            loader = Docx2txtLoader(str(file_path))
            docs = loader.load()
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

        

    except ValueError:
        raise 
    except Exception as e:
        raise ValueError(f"Error loading document '{file_path}': {e}")

    for doc in docs:
        doc.metadata["source"] = file_path.name
        doc.metadata["filename"] = file_path.name

        page = doc.metadata.get("page")
        if page is not None:
            try:
                doc.metadata["page"] = int(page) + 1
            except (ValueError, TypeError):
                doc.metadata["page"] = None
        else:
            doc.metadata["page"] = None

    return docs
    
def split_documents(documents: list[Document], chunk_size: int = 1000, chunk_overlap: int = 150) :

    if not documents:
        raise ValueError("The documents list is empty. Please provide valid documents to split.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators = ["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No chunks were created from the provided documents. Please check the input documents and splitting parameters.")

    return chunks

def count_source_files(folder_path: str) -> int:
    folder = Path(folder_path)

    if not folder.exists():
        return 0
    
    return sum(
        1
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    
            
    
        
