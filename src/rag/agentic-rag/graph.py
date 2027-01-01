from langgraph.graph import MessagesState, END, START, StateGraph
from langgraph.prebuilt import ToolNode

from query import (
    generate_query_or_respond,
    rewrite_question,
    generate_answer,
    grade_documents,
    retrieve_blog_posts,
)


# Route based on whether the model requested tool calls.
def route_on_tool_calls(state: MessagesState) -> str:
    """
    Decide whether the LLM wants to call a tool or respond directly.
    """
    last_message = state["messages"][-1]

    if getattr(last_message, "tool_calls", None):
        return "tools"

    return END


def build_graph() -> StateGraph:
    """
    Build the graph for the agentic RAG workflow.
    """
    workflow = StateGraph(MessagesState)

    # Register nodes
    workflow.add_node(generate_query_or_respond)
    workflow.add_node("retrieve", ToolNode([retrieve_blog_posts]))
    workflow.add_node(rewrite_question)
    workflow.add_node(generate_answer)

    # Define edges
    workflow.add_edge(START, "generate_query_or_respond")

    # Decide whether to retrieve
    workflow.add_conditional_edges(
        "generate_query_or_respond",
        # Assess LLM decision (call `retriever_tool` tool or respond to the user)
        route_on_tool_calls,
        {
            # Translate the condition outputs to nodes in our graph
            "tools": "retrieve",
            END: END,
        },
    )

    # Edges taken after the 'action' node is called.
    workflow.add_conditional_edges(
        "retrieve",
        # Assess agent decision
        grade_documents,
    )

    workflow.add_edge("generate_answer", END)
    workflow.add_edge("rewrite_question", "generate_query_or_respond")

    return workflow.compile()
    


def run_agentic_rag(graph: StateGraph) -> None:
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
                    ]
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