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


retriever_tool = retrieve_blog_posts


# --------------------------------------------------
# AGENTIC RAG
# --------------------------------------------------

response_model = init_chat_model(MODEL, temperature=0)


def generate_query_or_respond(state: MessagesState):
    """
    Call the model to genetate a response based on the currnt state. Given
    the question, it will decide to retrieve using the retriever tool, or simply respond to the user.
    """
    response = response_model.bind_tools([retrieve_blog_posts]).invoke(state["messages"])
    return {"messages": [response]}



class GradeDocuments(BaseModel):
    """
    Grade documents using a binary score for relevalce check.
    """
    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, 'no' if not relevant."
    )


grader_model = init_chat_model(MODEL, temperature=0)


def grade_documents(state: MessagesState) -> Literal["generate_answer", "rewrite_question"]:
    """
    Determine whether the retrieved documents are relevant to the question.
    """
    question = state["messages"][0].content
    context = state["messages"][-1].content

    prompt = GRADE_PROMPT.format(context=context, question=question)
    response = grader_model.with_structured_output(GradeDocuments).invoke(
        [{"role": "user", "content": prompt}]
    )
    if response.binary_score == "yes":
        return "generate_answer"
    return "rewrite_question"




def rewrite_question(state: MessagesState) -> str:
    """
    Rewrite the original user question.
    """
    question = state["messages"][0].content
    prompt = REWRITE_PROMPT.format(question=question)
    response = response_model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [HumanMessage(content=response.content)]}



def generate_answer(state: MessagesState) -> str:
    """
    Generate an answer from question and retrieved context.
    """
    questoin = state["messages"][0].content
    context = state["messages"][-1].content
    prompt = GENERATE_PROMPT.format(question=questoin, context=context)
    response = response_model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [response]}
    
