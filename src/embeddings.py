from sentence_transformers import SentenceTransformer
from chunking import load_pdfs, split_documents


# Load the embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Load and chunk PDFs
documents = load_pdfs()
chunks = split_documents(documents)

print(f"Loaded {len(documents)} PDFs.")
print(f"Created {len(chunks)} chunks.")


# Extract text from chunks
texts = [chunk["text"] for chunk in chunks]


# Create embeddings
embeddings = model.encode(texts)

print(f"Created {len(embeddings)} embeddings.")
print(f"Dimensions of each embedding: {len(embeddings[0])}")