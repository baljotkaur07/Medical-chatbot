
from typing import List

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader
)

from langchain_core.documents import Document

from langchain_huggingface import HuggingFaceEmbeddings


# Load PDF files
def load_pdf_files(data):
    loader = DirectoryLoader(
        data,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )

    documents = loader.load()
    return documents


# Filter document metadata
def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    minimal_docs = []

    for doc in docs:
        minimal_docs.append(
            Document(
                page_content=doc.page_content,
                metadata={
                    "source": doc.metadata.get("source")
                }
            )
        )

    return minimal_docs


# Download embedding model
def download_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return embeddings


# Initialize embeddings
embedding = download_embeddings()

print("Embedding model loaded successfully!")

