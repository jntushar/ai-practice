from typing import Literal

from langgraph.graph.state import CompiledStateGraph
from langgraph.graph import MessagesState, END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agentic_rag import (
    generate_query_or_respond,
    rewrite_question,
    generate_answer,
    grade_documents,
    retrieve_blog_posts,
    AgenticRAGState
)


def route_on_tool_calls(state: AgenticRAGState) -> str:
    """
    Decide whether the LLM wants to call a tool or respond directly.
    """
    last_message = state["messages"][-1]

    if getattr(last_message, "tool_calls", None):
        return "tools"

    return END


def route_after_grading(state: AgenticRAGState) -> Literal["generate_answer", "rewrite_question"]:
    """
    Decide whether to generate an answer or rewrite the question based on the grading result.
    """
    score = grade_documents(state)
    return "generate_answer" if score == "yes" else "rewrite_question"


def build_graph() -> CompiledStateGraph:
    """
    Build the graph for the agentic RAG workflow.
    """
    workflow = StateGraph(AgenticRAGState)

    # Register nodes
    workflow.add_node(generate_query_or_respond)
    workflow.add_node("retrieve", ToolNode([retrieve_blog_posts]))
    workflow.add_node(rewrite_question)
    workflow.add_node(generate_answer)

    # Define edges
    workflow.add_edge(START, "generate_query_or_respond")

    workflow.add_conditional_edges(
        "generate_query_or_respond",
        route_on_tool_calls,
        {
            "tools": "retrieve",
            END: END,
        },
    )

    workflow.add_conditional_edges(
        "retrieve",
        route_after_grading
    )

    workflow.add_edge("generate_answer", END)
    workflow.add_edge("rewrite_question", "generate_query_or_respond")

    return workflow.compile()
    


def run_agentic_rag(graph: CompiledStateGraph) -> None:
    print("\nAgentic RAG is ready! Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not question:
            continue

        print("\nAssistant:")

        try:
            # chunk represents the current state snapshot.
            for chunk in graph.stream(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": question,
                        }
                    ],
                    "original_question": question,
                    "current_question": question,
                },
                # Yield the complete current graph state after each graph step.
                stream_mode="values",
            ):
                last_message = chunk["messages"][-1]

                pretty_print = getattr(last_message, "pretty_print", None)
                if callable(pretty_print):
                    pretty_print()

        except Exception as e:
            print(f"Error: {e}")

        print()


def main():
    graph = build_graph()
    run_agentic_rag(graph)


if __name__ == "__main__":
    main()