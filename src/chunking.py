from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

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


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = []

    for document in documents:
        document_chunks = splitter.split_text(document["text"])

        for chunk in document_chunks:
            chunks.append({
                "source": document["source"],
                "text": chunk
            })

    return chunks


if __name__ == "__main__":
    documents = load_pdfs()

    print(f"Loaded {len(documents)} PDF files.")

    chunks = split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    for i, chunk in enumerate(chunks[:5]):
        print(f"\n========== CHUNK {i + 1} ==========")
        print(f"Source: {chunk['source']}")
        print(chunk["text"])