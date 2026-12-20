
import os
from typing import List

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader
)
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

def load_pdf_files(data):
    loader = DirectoryLoader(
        data,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )
    return loader.load()

def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    return [
        Document(
            page_content=doc.page_content,
            metadata={"source": doc.metadata.get("source")}
        )
        for doc in docs
    ]

# ONNX CPU embeddings
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={
        "device": "cpu",
        "backend": "onnx"
    },
    encode_kwargs={
        "normalize_embeddings": True,
        "batch_size": 8
    }
)

print("ONNX MiniLM embeddings initialized successfully!")