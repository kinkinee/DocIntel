import chromadb
import hashlib

# Initialize persistent ChromaDB storage
client = chromadb.PersistentClient(
    path="database/chroma_db"
)

# Create or access our collection
collection = client.get_or_create_collection(
    name="docintel_documents",
    metadata={"hnsw:space": "cosine"}
)



def store_chunks(chunks, embeddings, metadatas):

    if not (len(chunks) == len(embeddings) == len(metadatas)):
        raise ValueError(
            "Chunks, embeddings and metadata lengths must match."
        )

    if not chunks:
        return []

    ids = []

    for chunk, metadata in zip(chunks, metadatas):

        unique_key = (
            f"{metadata['filename']}_"
            f"{metadata['page_number']}_"
            f"{metadata['chunk_index']}"
        )

        chunk_id = hashlib.sha256(
            unique_key.encode()
        ).hexdigest()

        ids.append(chunk_id)

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return ids


def search_chunks(query_embedding, top_k=5):
    count = collection.count()

    if count == 0:
        return {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

    """
    Retrieve the most relevant document chunks.
    """
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )
    return results

def get_collection_count():
    """
    Return the total number of stored chunks.
    """

    return collection.count()
