import chromadb
from sentence_transformers import SentenceTransformer


# Load the embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Connect to our existing ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="ai_research_papers"
)


# Ask a question
query = "What is the main idea behind the Transformer architecture?"


# Convert the question into an embedding
query_embedding = model.encode(query).tolist()


# Search ChromaDB
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)


# Display results
for i, document in enumerate(results["documents"][0]):
    print(f"\n========== RESULT {i + 1} ==========")
    print(f"Source: {results['metadatas'][0][i]['source']}")
    print(f"Distance: {results['distances'][0][i]}")
    print(document)