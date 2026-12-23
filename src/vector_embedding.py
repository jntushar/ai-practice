import os
import logging

import numpy as np
from openai import OpenAI, OpenAIError


# --------------------------------------------------
# Configuration
# --------------------------------------------------

EMBEDDING_MODEL = "text-embedding-3-small"
TOP_K = 3

client = OpenAI()

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# FAQ Knowledge Base
# --------------------------------------------------

FAQS = [
    "How can I track my order?",
    "My payment was deducted twice.",
    "How do I request a refund?",
    "My package hasn't arrived.",
    "How can I change my delivery address?"
]


# --------------------------------------------------
# Embedding Generation
# --------------------------------------------------

def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a list of text inputs.
    """
    
    if not texts:
        raise ValueError("Input texts cannot be empty.")

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )

    # Preserve the original input order.
    embeddings = sorted(
        response.data,
        key=lambda item: item.index
    )

    return [item.embedding for item in embeddings]


# --------------------------------------------------
# FAQ Storage
# --------------------------------------------------

def initalize_faq_store() -> list[dict]:
    """
    Generate enbeddings for all FAQs and store them in memory.
    """

    logger.info("Initializing FAQ knowledge base...")

    embeddings = generate_embeddings(FAQS)

    faq_store = [
        {
            "question": question,
            "embedding": embedding
        }
        for question, embedding in zip(FAQS, embeddings)
    ]

    logger.info("Loaded %d FAQs successfully", len(faq_store))
    return faq_store


# --------------------------------------------------
# Similarity Calculation
# --------------------------------------------------

def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    """
    Calculate cosine similarity between teo vectors.
    """

    a = np.asarray(vector_a, dtype=np.float32)
    b = np.asarray(vector_b, dtype=np.float32)

    if a.shape != b.shape:
        raise ValueError("Vector dimensions must match.")

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Cannot compare zero vectors.")

    return float(np.dot(a, b) / (norm_a * norm_b))


# --------------------------------------------------
# FAQ Search
# --------------------------------------------------

def search_faqs(query: str, faq_store: list[dict], top_k: int = TOP_K) -> list[dict]:
    """
    Find the top-k most similar FAQs for a user query.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not faq_store:
        raise ValueError("FAQ store is empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # Generate embedding for user query.
    query_embedding = generate_embeddings([query])[0]

    results = []

    # Compare query embedding with every FAQ embedding.
    for faq in faq_store:
        score = cosine_similarity(query_embedding, faq["embedding"])
        results.append({
            "question": faq["question"],
            "similarity_score": score
        })

    # Sort by similarity score in descending order.
    results.sort(
        key=lambda result: result["similarity_score"],
        reverse=True
    )

    return results[:top_k]


# --------------------------------------------------
# Display Results
# --------------------------------------------------

def display_results(results: list[dict]) -> None:
    """
    Display matching FAQs and their similarity scores.
    """

    print("\nTop matching FAQs:")
    for index, result in enumerate(results, start=1):
        print(f"\n{index}. {result['question']}")
        print(
            f"Similarity: "
            f"{result['similarity_score']:.4f}"
        )


# --------------------------------------------------
# Main Application
# --------------------------------------------------

def main() -> None:

    try:
        #Initialize FAQ embeddings once.
        faq_store = initalize_faq_store()

        print("\nSemantic FAQ Search")
        print("Type 'exit' to quit.")

        while True:
            query = input("\nEnter your question: ").strip()

            if query.lower() == "exit":
                print("Goodbye!")
                break

            if not query:
                print("Please enter a question.")
                continue

            results = search_faqs(query, faq_store)
            display_results(results)

    except OpenAIError as error:
        logger.error("OpenAI API error: %s", error)

    except (ValueError, RuntimeError) as error:
        logger.error("Application error: %s", error)


if __name__ == "__main__":
    main()


# --------------------------------------------------
# Output
# --------------------------------------------------

"""
(venv) ➜  ai-practice git:(master) python3 src/vector_embedding.py 
INFO: Initializing FAQ knowledge base...
INFO: HTTP Request: POST https://api.openai.com/v1/embeddings "HTTP/1.1 200 OK"
INFO: Loaded 5 FAQs successfully

Semantic FAQ Search
Type 'exit' to quit.

Enter your question: I paid but my money got deducted two times.
INFO: HTTP Request: POST https://api.openai.com/v1/embeddings "HTTP/1.1 200 OK"

Top matching FAQs:

1. My payment was deducted twice.
Similarity: 0.8560

2. How do I request a refund?
Similarity: 0.3310

3. My package hasn't arrived.
Similarity: 0.2460

Enter your question: exit
Goodbye!
(venv) ➜  ai-practice git:(master) 
"""
