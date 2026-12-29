import os

import json
import glob
import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from util import generate_embedding

# Load environment variables from .env file
load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
MIN_CHUNK_LENGTH = 100

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="pc_emporium"
)



def chunk_text(text: str, min_chunk_length: int = MIN_CHUNK_LENGTH) -> list[str]:
    """
    Split text into chunks by paragraph (double newline).
    Chunks shorter than min_chunk_length characters are discarded,
    as they are unlickely to contain useful information on their own.
    """
    chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
    chunks = [chunk for chunk in chunks if len(chunk) >= min_chunk_length]
    return chunks


def ingest_policies() -> None: 
    """
    Load policies from individual Markdown files in data/policies/,
    chunk the text, generate an embedding for each chunk, and store in ChromaDB.
    """
    print("\n--- Ingesting policies ---")

    policy_files = glob.glob("../data/policies/*.md")

    for filepath in policy_files:
        filename = os.path.basename(filepath)
        slug = filename.replace(".md", "")

        with open(filepath, "r") as f:
            content = f.read()

        lines = content.split("\n")
        title = lines[0].replace("# ", "").strip()
        body = "\n\n".join(lines[1:]).strip()

        chunks = chunk_text(body)
        print(f"    {title}: {len(chunks)} chunk(s)")

        for i, chunk in enumerate(chunks):
            chunk_id = f"policy-{slug}-chunk-{i}"
            embedding = generate_embedding(openai_client, chunk, EMBEDDING_MODEL)

            collection.add(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{
                    "source": "policy",
                    "slug": slug,
                    "title": title
                }]
            )
    print(f"    Done. {len(policy_files)} policies ingested.")


def ingest_faqs() -> None:
    """
    Load FAQs from faqs.json, combine the question and answer into a single
    chunk, generate an embedding, and store in ChromaDB.
    Each FAQ is treated as a single chunk, as they are short bu design.
    """
    print("\n--- Ingesting FAQs ---")

    with open("../data/faqs.json", "r") as f:
        faqs = json.load(f)

    for faq in faqs:
        # Combine the question and answer so the embedding captures both
        text = f"Q: {faq['question']}\nA: {faq['answer']}"
        embedding = generate_embedding(openai_client, text, EMBEDDING_MODEL)
        print(f"    {faq['question']}: 1 chunk")

        collection.add(
            ids=[faq["id"]],
            embeddings=[embedding],
            documents=[text],
            metadatas=[{
                "source": "faq",
                "category": faq["category"],
                "question": faq["question"]
            }]
        )
    print(f"    Done. {len(faqs)} FAQs ingested.")


def ingest_blog_posts() -> None:
    """
    Load each Markdown file from data/blog-posts/, chunk the body text,
    generate an embedding for each chunk, and store in ChromaDB.
    The title (taken from the first line) and slug are stored as metadata.
    """
    print("\n--- Ingesting blog posts ---")

    blog_files = glob.glob("../data/blog-posts/*.md")

    for filepath in blog_files:
        filename = os.path.basename(filepath)
        slug = filename.replace(".md", "")

        with open(filepath, "r") as f:
            content = f.read()

        lines = content.split("\n")
        title = lines[0].replace("# ", "").strip()
        body = "\n\n".join(lines[1:]).strip()

        chunks = chunk_text(body)
        print(f"    {title}: {len(chunks)} chunk(s)")

        for i, chunk in enumerate(chunks):
            chunk_id = f"blog-{slug}-chunk-{i}"
            embedding = generate_embedding(openai_client, chunk, EMBEDDING_MODEL)

            collection.add(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{
                    "source": "blog",
                    "slug": slug,
                    "title": title
                }]
            )
    print(f"    Done. {len(blog_files)} blog posts ingested.")


def main() -> None:
    print("Starting ingestion...")
    print(f"Embedding model: {EMBEDDING_MODEL}")

    ingest_policies()
    ingest_faqs()
    ingest_blog_posts()

    total = collection.count()
    print(f"\nIngestion Complete. {total} chunks stored in ChromaDB.")
    

if __name__ == "__main__":
    main()