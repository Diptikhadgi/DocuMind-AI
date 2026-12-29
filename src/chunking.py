
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter


SECTION_HEADINGS = [
    "PROFESSIONAL SUMMARY",
    "TECHNICAL SKILLS",
    "EXPERIENCE",
    "PROJECTS",
    "EDUCATION",
    "CERTIFICATIONS"
]


def split_into_sections(text):

    pattern = (
        r"(?m)^\s*("
        + "|".join(re.escape(h) for h in SECTION_HEADINGS)
        + r")\s*$"
    )

    matches = list(re.finditer(pattern, text, re.IGNORECASE))

    sections = []

    if not matches:
        return [("GENERAL", text.strip())]

    # Text before first heading
    if matches[0].start() > 0:
        intro = text[:matches[0].start()].strip()

        if intro:
            sections.append(("GENERAL", intro))

    for i, match in enumerate(matches):

        section_name = match.group(1).upper()

        start = match.end()

        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)

        section_text = text[start:end].strip()

        if section_text:
            sections.append((section_name, section_text))

    return sections


def create_chunks(pages):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    all_chunks = []
    global_chunk_number = 0

    for page_data in pages:

        text = page_data.get("text", "")

        if not text.strip():
            continue

        sections = split_into_sections(text)

        for section_name, section_text in sections:

            chunks = splitter.split_text(section_text)

            for chunk in chunks:

                global_chunk_number += 1

                all_chunks.append({
                    "text": chunk,
                    "section": section_name,
                    "page": page_data["page"],
                    "chunk": global_chunk_number
                })

    return all_chunks
