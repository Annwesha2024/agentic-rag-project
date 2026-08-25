from pathlib import Path
from pypdf import PdfReader

PDF_FOLDER = Path("data/raw")


def load_pdfs():
    documents = []

    for pdf_file in PDF_FOLDER.glob("*.pdf"):
        reader = PdfReader(pdf_file)

        text = ""

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

        documents.append({
            "source": pdf_file.name,
            "text": text
        })

    return documents


if __name__ == "__main__":
    documents = load_pdfs()

    print(f"Loaded {len(documents)} PDF files.")

    for document in documents:
        print(
            f"{document['source']} → "
            f"{len(document['text'])} characters"
        )