
from src.document_processor import extract_text_from_pdf
from src.chunking import create_chunks

print("DocuMind AI PDF Test")

file_path = input("Enter PDF file path: ").strip().strip('"')

with open(file_path, "rb") as file:

    class UploadedPDF:
        def getvalue(self):
            return file.read()

    uploaded_file = UploadedPDF()

    pages = extract_text_from_pdf(uploaded_file)

    print("\nExtracted Pages:", len(pages))

    chunks = create_chunks(pages)

    print("Total Chunks:", len(chunks))

    if chunks:
        print("\nFirst Chunk:")
        print(chunks[0]["text"])

        print("\nSource Page:", chunks[0]["page"])
