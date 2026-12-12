
import pymupdf


def extract_text_from_pdf(pdf_bytes):
    """
    Extract text from every page of a PDF.

    Returns:
        A list containing page numbers and extracted text.
    """

    document = pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    extracted_pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text")

        extracted_pages.append({
            "page_number": page_number,
            "text": text.strip()
        })

    document.close()

    return extracted_pages
