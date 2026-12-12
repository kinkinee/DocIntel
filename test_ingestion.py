
from pathlib import Path

from services.ingestion_service import ingest_pdf


# Ask for a PDF path
pdf_path = input("Enter PDF file path: ").strip().strip('"')

pdf_file = Path(pdf_path)

if not pdf_file.exists():
    raise FileNotFoundError("PDF file not found.")

if pdf_file.suffix.lower() != ".pdf":
    raise ValueError("Please provide a PDF file.")

# Read PDF as bytes
pdf_bytes = pdf_file.read_bytes()

# Run ingestion pipeline
result = ingest_pdf(
    pdf_bytes,
    pdf_file.name
)

print("\nDOCUMENT INGESTION REPORT")
print("------------------------------")

for key, value in result.items():
    print(f"{key}: {value}")
