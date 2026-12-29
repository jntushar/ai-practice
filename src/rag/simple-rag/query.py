import os

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from chromadb.api.types import QueryResult

from util import generate_embedding


load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 5

SYSTEM_PROMPT = """
You are a helpful assistant for PC Emporium, a PC components retailer.

Answer the user's question using only the provided context.

If the context does not contain enough information, say:
"I'm sorry, I don't have enough information to answer that question."

Do not make up information that is not present in the context.
"""

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="pc_emporium"
)


def retrieve(question: str) -> QueryResult:
    """
    Retrieve the most semantically similar chunks for a question.   
    """
    question_embedding = generate_embedding(openai_client, question, EMBEDDING_MODEL)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"]    
    )
    return results


def generate_answer(question: str, context_chunks: list[str]) -> str:
    """
    Generate an answer using the retrieved context.
    """
    context = "\n\n---\n\n".join(context_chunks)

    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ]
    )
    content = response.choices[0].message.content

    if content is None:
        raise ValueError("OpenAI returned no text content.")

    return content


def ask(question: str) -> str:
    """
    Full RAG pipeline: Retrieve revelant chunks, then generate an answer.
    """
    print(f"\nQuestion: {question}")
    print("\nSearching knowledge base...")

    # Step 1: Retrieve the most relevant chunks from ChromaDB
    results = retrieve(question)
    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    # Show the reader what was retrieved (for transparency)
    print(f"\nTop {TOP_K} most relevant chunks found:")
    for i, (chunk, metadata, distance) in enumerate(zip(chunks, metadatas, distances)):
        print(f"\n  [{i+1}] Source: {metadata['source']} | Title: {metadata.get('title', metadata.get('question', 'N/A'))} | Distance: {round(distance, 4)}")
        print(f"       {chunk[:150]}...")

    # Step 2: Generate an answer using the retrieved chunks as context
    print("\nGenerating answer...")
    answer = generate_answer(question, chunks)
    return answer


def main():
    print("PC Emporium RAG — type your question or 'quit' to exit.")
    print("=" * 60)

    while True:
        question = input("\nYour Question: ").strip()

        if question.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        if not question:
            continue

        answer = ask(question)
        print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    main()