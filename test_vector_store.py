
from services.embedding_service import generate_embedding
from services.vector_store import (
    store_chunks,
    search_chunks,
    get_collection_count
)

# Sample document chunks
chunks = [
    "The company generated revenue of 50 crore rupees during FY2025.",
    "The company employed 250 people across its offices.",
    "The company's net profit during FY2025 was 12 crore rupees."
]

# Generate embeddings
embeddings = [
    generate_embedding(chunk)
    for chunk in chunks
]

# Attach metadata to each chunk
metadatas = [
    {
        "filename": "annual_report.pdf",
        "page_number": 1,
        "chunk_index": 0
    },
    {
        "filename": "annual_report.pdf",
        "page_number": 2,
        "chunk_index": 1
    },
    {
        "filename": "annual_report.pdf",
        "page_number": 3,
        "chunk_index": 2
    }
]

# Store everything in ChromaDB
ids = store_chunks(
    chunks,
    embeddings,
    metadatas
)

print("Stored successfully!")
print("Inserted IDs:", ids)

print("\nTotal stored chunks:", get_collection_count())


# Test similarity search
question = "What was the company's revenue in 2025?"

query_embedding = generate_embedding(
    question,
    is_query=True
)

results = search_chunks(
    query_embedding,
    top_k=2
)

print("\nRetrieved results:")

for i, document in enumerate(results["documents"][0]):

    print(f"\nResult {i + 1}:")
    print("Text:", document)
    print("Metadata:", results["metadatas"][0][i])
    print("Distance:", results["distances"][0][i])
