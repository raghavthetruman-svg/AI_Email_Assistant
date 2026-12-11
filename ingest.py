
import pymupdf
import re
from pathlib import Path


# ==========================================
# 1. IDENTIFY THE PDF
# ==========================================

PDF_PATH = Path(
    "Corpus/TravelMate_AI_Travel_Knowledge_Corpus.pdf"
)


# ==========================================
# 2. EXTRACT AND CHUNK PARAGRAPHS
# ==========================================

def extract_text_from_pdf(pdf_path):

    document = pymupdf.open(pdf_path)

    chunks = []

    chunk_number = 0

    for page_number, page in enumerate(document, start=1):

        blocks = page.get_text("blocks", sort=True)

        current_section = "General"

        for block in blocks:

            text = block[4].strip()

            # Normalise spaces and line breaks
            text = re.sub(r"\s+", " ", text).strip()

            # Remove repeated footer
            if text.startswith("TravelMate AI | Hackathon"):
                continue

            # Remove document title
            if text.startswith("TRAVELMATE AI"):
                continue

            # Identify section headings
            if re.match(r"^\d+\.\s", text):

                current_section = text
                continue

            # Ignore short or empty blocks
            if len(text) < 80:
                continue

            # Create a unique chunk ID
            chunk_number += 1

            chunk = {
                "id": f"chunk_{chunk_number}",
                "text": f"Section: {current_section}\n\n{text}",
                "section": current_section,
                "page": page_number
            }

            chunks.append(chunk)

    document.close()

    return chunks


# ==========================================
# 3. RUN THE EXTRACTION
# ==========================================

if __name__ == "__main__":

    print("Reading Travel Knowledge Corpus...")

    extracted_chunks = extract_text_from_pdf(PDF_PATH)

    print("\nPDF processing completed!")

    print("Total paragraph chunks:", len(extracted_chunks))

    print("\nFirst 3 paragraph chunks:\n")

    for chunk in extracted_chunks[:3]:

        print("\nChunk ID:", chunk["id"])

        print("Section:", chunk["section"])

        print("Page:", chunk["page"])

        print("Content:", chunk["text"])

        print("-" * 60)
