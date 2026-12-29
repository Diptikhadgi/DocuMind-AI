
from src.document_processor import extract_text_from_pdf
from src.chunking import create_chunks

# Resume PDF path
PDF_PATH = "Dipti_Khadgi_Resume.pdf"

# Read PDF
with open(PDF_PATH, "rb") as file:

    class UploadedFile:
        def getvalue(self):
            return file.read()

    uploaded_file = UploadedFile()

    pages = extract_text_from_pdf(uploaded_file)

# Generate chunks
chunks = create_chunks(pages)

print("\nTotal Pages:", len(pages))
print("Total Chunks:", len(chunks))

# Display chunks
for index, chunk in enumerate(chunks, start=1):

    print("\n" + "=" * 60)
    print("SECTION:", chunk["section"])
    print("PAGE:", chunk["page"])
    print("CHUNK NUMBER:", chunk["chunk"])
    print("-" * 60)
    print(chunk["text"])
