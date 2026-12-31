import requests
import bs4
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from dotenv import load_dotenv

load_dotenv()


COLLECTION_NAME = "lilian_weng_blog_posts"
DB_PATH = "./chroma_db"

urls = [
    "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
    "https://lilianweng.github.io/posts/2024-07-07-hallucination/",
    "https://lilianweng.github.io/posts/2024-04-12-diffusion-video/"
]


def load_web_page(url: str, bs_kwargs: dict | None = None) -> list[Document]:
    response = requests.get(url, timeout=20)
    response.raise_for_status()
    soup = bs4.BeautifulSoup(response.text, "html.parser", **(bs_kwargs or {}))
    return [Document(page_content=soup.get_text(), metadata={"source": url})]


def split_documents(documents: list[Document]) -> list[Document]:
    text_splitters = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=100,
            chunk_overlap=50
        )
    doc_splits = text_splitters.split_documents(documents)
    return doc_splits


def load_and_chunk_data() -> list[Document]:
    
    docs = [load_web_page(url) for url in urls]
    documents = [item for sublist in docs for item in sublist]
    return split_documents(documents)


def ingest():
    docs = [load_web_page(url) for url in urls]
    documents = [item for sublist in docs for item in sublist]

    chunks = split_documents(documents)
    
    vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=DB_PATH,
            embedding_function=OpenAIEmbeddings()
        )
    vector_store.add_documents(chunks)


if __name__ == "__main__":
    ingest()
