import chromadb
from sentence_transformers import SentenceTransformer

from chunking import load_pdfs, split_documents


# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Load and chunk PDFs
documents = load_pdfs()
chunks = split_documents(documents)

print(f"Loaded {len(documents)} PDFs.")
print(f"Created {len(chunks)} chunks.")


# Create a persistent ChromaDB client
client = chromadb.PersistentClient(
    path="./chroma_db"
)


# Create or get our collection
collection = client.get_or_create_collection(
    name="ai_research_papers"
)


# Extract chunk text
texts = [chunk["text"] for chunk in chunks]


# Generate embeddings
embeddings = model.encode(texts).tolist()


# Create unique IDs
ids = [f"chunk_{i}" for i in range(len(chunks))]


# Store source information
metadatas = [
    {"source": chunk["source"]}
    for chunk in chunks
]


# Add everything to ChromaDB
collection.upsert(
    ids=ids,
    documents=texts,
    embeddings=embeddings,
    metadatas=metadatas
)


print(f"Stored {collection.count()} chunks in ChromaDB.")