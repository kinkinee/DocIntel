
import hashlib

from services.pdf_processor import extract_text_from_pdf
from services.chunking import chunk_text
from services.embedding_service import generate_embeddings
from services.vector_store import store_chunks


def ingest_pdf(pdf_bytes, filename):
    """
    Process a text-based PDF and store its chunks
    and embeddings in ChromaDB.
    """

    # STEP 1: Generate a unique document ID
    document_id = hashlib.sha256(pdf_bytes).hexdigest()

    # STEP 2: Extract text page by page
    pages = extract_text_from_pdf(pdf_bytes)

    all_chunks = []
    all_metadatas = []

    # STEP 3: Generate chunks and metadata
    for page in pages:

        page_number = page["page_number"]
        text = page["text"]

        if not text.strip():
            continue

        chunks = chunk_text(
            text,
            chunk_size=800,
            overlap=120
        )

        for chunk_index, chunk in enumerate(chunks):

            all_chunks.append(chunk)

            all_metadatas.append({
                "document_id": document_id,
                "filename": filename,
                "page_number": page_number,
                "chunk_index": chunk_index
            })

    if not all_chunks:
        raise ValueError(
            "No extractable text found. "
            "This may be a scanned PDF."
        )

    # STEP 4: Generate embeddings
    embeddings = generate_embeddings(all_chunks)

    # STEP 5: Store everything in ChromaDB
    ids = store_chunks(
        all_chunks,
        embeddings,
        all_metadatas
    )

    return {
        "document_id": document_id,
        "filename": filename,
        "pages_processed": len(pages),
        "chunks_created": len(all_chunks),
        "chunks_stored": len(ids)
    }
