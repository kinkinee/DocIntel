import os
from dotenv import load_dotenv
from google import genai
from services.embedding_service import generate_embedding
from services.vector_store import search_chunks

load_dotenv()

# Initialize Gemini client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

GEMINI_MODEL = os.getenv("model")

if not GEMINI_MODEL:
    raise ValueError("GEMINI_MODEL not found in .env")


def ask_question(question, top_k=5):

    # STEP 1: Generate question embedding
    query_embedding = generate_embedding(
        question,
        is_query=True
    )

    # STEP 2: Retrieve relevant chunks
    results = search_chunks(
        query_embedding,
        top_k=top_k
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    if not documents:
        return {
            "answer": "No relevant documents were found.",
            "sources": []
        }

    # STEP 3: Construct context
    context_parts = []
    sources = []

    for i, document in enumerate(documents):

        metadata = metadatas[i]

        filename = metadata.get("filename", "Unknown")
        page = metadata.get("page_number", "Unknown")

        source_label = f"Source {i + 1}"

        context_parts.append(
            f"[{source_label} | {filename} | Page {page}]\n"
            f"{document}"
        )

        sources.append({
            "source": source_label,
            "filename": filename,
            "page_number": page,
            "distance": distances[i]
        })

    context = "\n\n".join(context_parts)

    # STEP 4: Construct the LLM prompt
    prompt = f"""
    You are DocIntel, a document intelligence assistant.

    Answer the user's question using ONLY the
    information provided in the context below.

    If the answer is not available in the context,
    clearly state that the documents do not contain
    sufficient information.

    Cite your sources using their source labels.

    CONTEXT:
    {context}

    USER QUESTION:
    {question}

    ANSWER:
    """

    # STEP 5: Send context and question to Gemini
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return {
        "answer": response.text,
        "sources": sources
    }
