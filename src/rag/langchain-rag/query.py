from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough
) 
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
COLLECTION_NAME = "pc_emporium"
DB_PATH = "./chroma_db"
TOP_K = 5


def format_documents(documents) -> str: 
    return "\n\n".join(doc.page_content for doc in documents)


def build_rag_chain():
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    retriever = vector_store.as_retriever(
        search_kwargs={"k": TOP_K}
    )

    prompt = ChatPromptTemplate.from_template(
        """
        You are a helpful PC Emporium assistant.

        Answer the question using only the provided context.
        If the context does not contain the answer, say
        that you do not know.

        Context:
        {context}

        Question:
        {question}
        """
    )

    llm = ChatOpenAI(
        model=CHAT_MODEL,
        temperature=0
    )

    chain = (
        {
            "context": retriever | RunnableLambda(format_documents),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


if __name__ == "__main__":
    rag_chain = build_rag_chain()

    while True:
        question = input("\nAsk: ")

        if question.lower() == "exit":
            break

        answer = rag_chain.invoke(question)

        print(f"\nAnswer: {answer}")
