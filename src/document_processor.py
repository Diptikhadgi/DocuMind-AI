
from pypdf import PdfReader
from io import BytesIO


def extract_text_from_pdf(uploaded_file):
    """
    Extract text from an uploaded PDF.
    Returns text along with page numbers.
    """

    pdf_reader = PdfReader(BytesIO(uploaded_file.getvalue()))

    extracted_pages = []

    for page_number, page in enumerate(pdf_reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():
            extracted_pages.append({
                "page": page_number,
                "text": text.strip()
            })

    return extracted_pages
