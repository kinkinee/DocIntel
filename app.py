
import streamlit as st
import hashlib

from services.ingestion_service import ingest_pdf
from services.rag_pipeline import ask_question
from services.vector_store import get_collection_count


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="DocIntel",
    page_icon="",
    layout="wide"
)


# --------------------------------
# SESSION STATE
# --------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = set()


# --------------------------------
# HEADER
# --------------------------------

st.title("DocIntel")
st.caption(
    "AI-powered Document Intelligence using "
    "Retrieval-Augmented Generation (RAG)"
)

st.divider()


# --------------------------------
# SIDEBAR: DOCUMENT UPLOAD
# --------------------------------

with st.sidebar:

    st.header("📂 Document Library")

    uploaded_files = st.file_uploader(
        "Upload your PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        st.write(
            f"**{len(uploaded_files)} PDF(s) selected**"
        )

        if st.button(
            "Process Documents",
            use_container_width=True
        ):

            for uploaded_file in uploaded_files:

                pdf_bytes = uploaded_file.getvalue()

                document_hash = hashlib.sha256(
                    pdf_bytes
                ).hexdigest()

                if document_hash in st.session_state.indexed_docs:
                    st.info(
                        f"{uploaded_file.name} is already indexed."
                    )
                    continue

                try:

                    with st.status(
                        f"Processing {uploaded_file.name}...",
                        expanded=True
                    ) as status:

                        st.write("Extracting PDF text...")

                        result = ingest_pdf(
                            pdf_bytes,
                            uploaded_file.name
                        )

                        st.write("Generating embeddings...")
                        st.write("Storing vectors in ChromaDB...")

                        st.session_state.indexed_docs.add(
                            document_hash
                        )

                        status.update(
                            label=f"{uploaded_file.name} indexed!",
                            state="complete"
                        )

                    st.success(
                        f"Successfully indexed {uploaded_file.name}"
                    )

                    st.write(
                        f"Pages: {result['pages_processed']}"
                    )

                    st.write(
                        f"Chunks: {result['chunks_stored']}"
                    )

                except Exception as e:

                    st.error(
                        f"Error processing {uploaded_file.name}: {e}"
                    )

    st.divider()

    st.subheader("Database Statistics")

    st.metric(
        "Total Stored Chunks",
        get_collection_count()
    )

    if st.button(
        "Clear Chat",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()


# --------------------------------
# MAIN CHAT INTERFACE
# --------------------------------

st.subheader("💬 Ask Your Documents")

st.write(
    "Ask questions about the information contained "
    "in your uploaded PDF documents."
)


# Display previous conversations

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("View Source References"):

                    for source in sources:

                        st.markdown(
                            f"""
                            **{source['source']}**

                            - Document: {source['filename']}
                            - Page: {source['page_number']}
                            - Distance: {source['distance']:.4f}
                            """
                        )


# --------------------------------
# USER QUESTION
# --------------------------------

question = st.chat_input(
    "Ask something about your documents..."
)


if question:

    if get_collection_count() == 0:

        st.warning(
            "Please upload and process a PDF before asking questions."
        )

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        try:

            with st.spinner(
                "DocIntel is searching your documents..."
            ):

                result = ask_question(
                    question,
                    top_k=5
                )

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"]
            })

        except Exception as e:

            st.session_state.messages.append({
                "role": "assistant",
                "content": f"An error occurred: {e}",
                "sources": []
            })

        st.rerun()
