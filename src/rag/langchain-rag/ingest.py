import os
import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "pc_emporium"
DB_PATH = "./chroma_db"


def load_markdown_documents() -> list[Document]:
    documents = []

    for path in Path("../data").rglob("*.md"):
        loader = TextLoader(str(path), encoding="utf-8")
        documents.extend(loader.load())

    return documents


def load_faq_documents() -> list[Document]:
    documents = []

    with open("../data/faqs.json", "r", encoding="utf-8") as file:
        faqs = json.load(file)

    for faq in faqs:
        document = Document(
            page_content=f"""
            Question: {faq['question']}
            Answer: {faq['answer']}
            """.strip(),
            metadata={
                "source": "data/faqs.json",
                "type": "faq",
                "question": faq["question"],
            },
        )

        documents.append(document)

    return documents


def load_documents() -> list[Document]:
    documents = []

    documents.extend(load_markdown_documents())
    documents.extend(load_faq_documents())

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(documents)


def ingest():
    documents = load_documents()
    chunks = split_documents(documents)

    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunks)}")

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    vector_store.add_documents(chunks)
    print("Ingestion Completed")


if __name__ == "__main__":
    ingest()