
import os
from dotenv import load_dotenv

from src.helper import (
    load_pdf_files,
    filter_to_minimal_docs,
    download_embeddings
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore


# Load environment variables
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME",
    "medical-bot-minilm"
)

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY not found in .env file")


# Load PDF documents
extracted_data = load_pdf_files(data="data/")

if not extracted_data:
    raise ValueError("No PDF documents found in the data folder.")


# Filter documents
filter_data = filter_to_minimal_docs(extracted_data)

if not filter_data:
    raise ValueError("No valid document content found.")


# Split documents into chunks
def text_split(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return text_splitter.split_documents(docs)


text_chunks = text_split(filter_data)

print("Total text chunks:", len(text_chunks))


# Generate embeddings
embeddings = download_embeddings()


# Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)

index = pc.Index(PINECONE_INDEX_NAME)

# Verify index dimension
index_description = pc.describe_index(PINECONE_INDEX_NAME)

if index_description.dimension != 384:
    raise ValueError(
        "Pinecone index dimension must be 384."
    )


# Check existing records
stats = index.describe_index_stats()
existing_count = stats.total_vector_count

print("Existing Pinecone records:", existing_count)


# Generate stable IDs for document chunks
for i, document in enumerate(text_chunks):
    document.metadata["id"] = f"medical-doc-{i}"


# Check existing IDs in Pinecone
existing_ids = set()

for start in range(0, len(text_chunks), 100):
    batch_ids = [
        f"medical-doc-{i}"
        for i in range(start, min(start + 100, len(text_chunks)))
    ]

    response = index.fetch(ids=batch_ids)

    existing_ids.update(response.vectors.keys())


# Select only documents that are not already uploaded
remaining_chunks = [
    document
    for document in text_chunks
    if document.metadata["id"] not in existing_ids
]

print("Remaining chunks to upload:", len(remaining_chunks))


# Upload remaining documents
if remaining_chunks:

    docsearch = PineconeVectorStore(
        index=index,
        embedding=embeddings
    )

    docsearch.add_documents(
        documents=remaining_chunks,
        ids=[
            document.metadata["id"]
            for document in remaining_chunks
        ],
        batch_size=32
    )

    print("Remaining documents uploaded successfully!")

else:
    print("All document chunks are already uploaded!")


# Verify final record count
final_stats = index.describe_index_stats()

print(
    "Final Pinecone record count:",
    final_stats.total_vector_count
)

print("Indexing process completed!")
