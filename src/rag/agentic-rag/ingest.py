import requests
import bs4

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from constants import COLLECTION_NAME, DB_PATH, CHUNK_SIZE, CHUNK_OVERLAP, BLOG_URLS


load_dotenv()


def load_web_page(url: str) -> list[Document]:
    response = requests.get(url, timeout=20)
    response.raise_for_status()

    soup = bs4.BeautifulSoup(response.text, "html.parser")
    content = soup.get_text(separator=" ", strip=True)

    return [Document(page_content=content, metadata={"source": url})]


def split_documents(documents: list[Document]) -> list[Document]:
    text_splitters = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
    return text_splitters.split_documents(documents)


def ingest():
    docs = [load_web_page(url) for url in BLOG_URLS]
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
