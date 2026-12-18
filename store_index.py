

from dotenv import load_dotenv
import os

from src.helper import (
    load_pdf_files,
    filter_to_minimal_docs,
    download_embeddings
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore


# Load environment variables
load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# Check Pinecone API key
if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY not found in .env file")


# Load PDF files
extracted_data = load_pdf_files(data="data/")

# Filter documents
filter_data = filter_to_minimal_docs(extracted_data)


# Split documents into chunks
def text_split(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return text_splitter.split_documents(docs)


text_chunks = text_split(filter_data)

print("Total text chunks:", len(text_chunks))


# Download embeddings
embeddings = download_embeddings()


# Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "medical-bot"

# Create index if it does not exist
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

# Connect to existing index
index = pc.Index(index_name)

# Check existing record count
stats = index.describe_index_stats()
existing_count = stats["total_vector_count"]

print("Existing Pinecone records:", existing_count)


# Upload only remaining chunks
if existing_count < len(text_chunks):

    remaining_chunks = text_chunks[existing_count:]

    print("Remaining chunks to upload:", len(remaining_chunks))

    docsearch = PineconeVectorStore.from_documents(
    documents=remaining_chunks,
    embedding=embeddings,
    index_name=index_name,
    batch_size=32
)

    print("Remaining documents uploaded successfully!")
else:
    print("All chunks are already uploaded!")


# Verify final record count
final_stats = index.describe_index_stats()

print("Final Pinecone record count:",
      final_stats["total_vector_count"])

print("Indexing process completed!")
