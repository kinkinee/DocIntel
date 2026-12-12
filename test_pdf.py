import pymupdf
from services.pdf_processor import extract_text_from_pdf
from services.chunking import chunk_text

# Create a sample PDF for testing
doc = pymupdf.open()
page = doc.new_page()
page.insert_text(
    (72, 72),
    "Document Intelligence is the use of AI "
    "to extract and understand information "
    "from documents."
)

pdf_bytes = doc.tobytes()
doc.close()

# Extract PDF text
pages = extract_text_from_pdf(pdf_bytes)
print("Extracted pages:")
print(pages)

# Chunk extracted text
for page in pages:
    chunks = chunk_text(page["text"])
    print("\nGenerated chunks:")
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i + 1}: {chunk}")
