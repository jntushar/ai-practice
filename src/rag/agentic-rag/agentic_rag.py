from typing import Literal

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

from prompt import GRADE_PROMPT, GENERATE_PROMPT, REWRITE_PROMPT
from constants import MODEL, COLLECTION_NAME, DB_PATH


load_dotenv()

RESPONSE_MODEL = init_chat_model(MODEL, temperature=0)


# --------------------------------------------------
# TOOLS
# --------------------------------------------------


def _get_retriever() -> VectorStoreRetriever:
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=DB_PATH,
        embedding_function=OpenAIEmbeddings()
    )
    return vector_store.as_retriever()


@tool
def retrieve_blog_posts(query: str) -> str:
    """
    Search and return information about Lilian Weng blog posts.
    """
    retriever = _get_retriever()
    retrieved_docs = retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in retrieved_docs])


# --------------------------------------------------
# NODES
# --------------------------------------------------


def generate_query_or_respond(state: MessagesState):
    """
    Call the model to genetate a response based on the currnt state. Given
    the question, it will decide to retrieve using the retriever tool, or simply respond to the user.
    """
    response = RESPONSE_MODEL.bind_tools([retrieve_blog_posts]).invoke(state["messages"])
    return {"messages": [response]}


class AgenticRAGState(MessagesState):
    original_question: str
    current_question: str


class GradeDocuments(BaseModel):
    """
    Grade documents using a binary score for relevalce check.
    """
    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, 'no' if not relevant."
    )


def grade_documents(state: AgenticRAGState) -> Literal["yes", "no"]:
    """
    Determine whether the retrieved documents are relevant to the question.
    """
    question = state["current_question"]
    context = state["messages"][-1].content

    prompt = GRADE_PROMPT.format(context=context, question=question)
    response = RESPONSE_MODEL.with_structured_output(GradeDocuments).invoke(
        [{"role": "user", "content": prompt}]
    )
    return response.binary_score



def rewrite_question(state: AgenticRAGState) -> dict:
    """
    Rewrite the original user question.
    """
    question = state["current_question"]
    prompt = REWRITE_PROMPT.format(question=question)
    response = RESPONSE_MODEL.invoke(
        [{"role": "user", "content": prompt}]
    )
    rewritten_question = response.content
    return {
        "current_question": rewritten_question,
        "messages": [HumanMessage(content=rewritten_question)]
    }



def generate_answer(state: AgenticRAGState) -> dict:
    """
    Generate an answer from question and retrieved context.
    """
    question = state["original_question"]
    context = state["messages"][-1].content
    prompt = GENERATE_PROMPT.format(question=question, context=context)
    response = RESPONSE_MODEL.invoke(
        [{"role": "user", "content": prompt}]
    )
    return {"messages": [response]}
    

