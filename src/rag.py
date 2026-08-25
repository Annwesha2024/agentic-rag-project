import os

import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer


load_dotenv()


# -----------------------------
# Models and database
# -----------------------------

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_collection(
    name="ai_research_papers"
)


# -----------------------------
# Retrieval
# -----------------------------

def retrieve_documents(question, k=3):
    """
    Convert the question into an embedding
    and retrieve the most relevant chunks.
    """

    question_embedding = embedding_model.encode(
        question
    ).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=k
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    return documents, metadatas, distances


# -----------------------------
# Generation
# -----------------------------

def generate_answer(question, documents):
    """
    Generate an answer using only the retrieved context.
    """

    context = "\n\n".join(documents)

    prompt = f"""
You are a helpful AI assistant answering questions about
technical research papers.

Use ONLY the provided context to answer the question.

If the context does not contain enough information,
say that the information is not available in the
provided documents.

Context:
{context}

Question:
{question}

Answer:
"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


# -----------------------------
# Complete RAG pipeline
# -----------------------------

def rag(question):
    """
    Complete Naive RAG pipeline.
    """

    documents, metadatas, distances = retrieve_documents(
        question
    )

    answer = generate_answer(
        question,
        documents
    )

    return answer, metadatas, distances


# -----------------------------
# Test
# -----------------------------

if __name__ == "__main__":

    question = input("Ask a question: ")

    answer, sources, distances = rag(question)

    print("\n========== ANSWER ==========\n")
    print(answer)

    print("\n========== SOURCES ==========\n")

    for i, source in enumerate(sources):
        print(
            f"{i + 1}. {source['source']} "
            f"(distance: {distances[i]:.4f})"
        )