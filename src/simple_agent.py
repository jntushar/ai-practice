import os
import json

from openai import OpenAI
from dotenv import load_dotenv
from langsmith import traceable
from langsmith.wrappers import wrap_openai


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_ITERATIONS = 5

client = wrap_openai(OpenAI(api_key=os.getenv("OPENAI_API_KEY")))


# --------------------------------------------------
# 2. Agent Instructions
# --------------------------------------------------

SYSTEM_PROMPT = """
You are an order support agent.

Follow these rules strictly:

1. Always call get_order_status before responding.
2. If status is refund_stuck:
   - You MUST call create_support_ticket.
   - Do NOT ask the user for confirmation.
   - Do NOT finish your response without attempting ticket creation.
3. If status is delivered or processing:
   - Do not create a ticket.
4. If status is not_found:
   - Inform the user that the order was not found.
5. After all required tool calls, summarize the outcome.
6. Never claim an action succeeded unless the tool confirms it.
"""


# --------------------------------------------------
# 3. Tool Definitions
# --------------------------------------------------

tools = [
    {
        "type": "function",
        "name": "get_order_status",
        "description": "Fetch the order status for the given order_id",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "Order ID"
                }
            },
            "required": ["order_id"],
            "additionalProperties": False
        }
    },
    {
        "type": "function",
        "name": "create_support_ticket",
        "description": "Creates a support ticket for the given order_id",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "Order ID"
                }
            },
            "required": ["order_id"],
            "additionalProperties": False
        }
    }
]


# --------------------------------------------------
# 4. Mock Tool Implementations
# --------------------------------------------------

@traceable(name="Get Order Status", run_type="tool")
def get_order_status(order_id: str) -> dict:

    mock_orders = {
        "ORD101": {
            "status": "refund_stuck",
            "description": "Refund has been pending for 12 days."
        },
        "ORD102": {
            "status": "delivered",
            "description": "Order delivered successfully."
        },
        "ORD103": {
            "status": "processing",
            "description": "Order is being processed."
        }
    }

    return mock_orders.get(order_id, {
        "status": "not_found",
        "description": "Order not found."
    })


@traceable(name="Create Support Ticket", run_type="tool")
def create_support_ticket(order_id: str) -> dict:

    print(f"Created support ticket for {order_id}")

    return {
        "success": True,
        "ticket_id": "TICKET-1001"
    }


# --------------------------------------------------
# 5. Register Available Functions
# --------------------------------------------------

available_functions = {
    "get_order_status": get_order_status,
    "create_support_ticket": create_support_ticket
}


# --------------------------------------------------
# 6. Agent Execution Loop
# --------------------------------------------------

@traceable(name="Refund Agent")
def run_agent(user_input: str):

    print(f"\nUser: {user_input}\n")

    # Initial LLM call
    response = client.responses.create(
        model=MODEL,
        instructions=SYSTEM_PROMPT,
        input=user_input,
        tools=tools
    )

    # Continue until the LLM has no more tool calls
    for iteration in range(MAX_ITERATIONS):

        function_outputs = []

        for item in response.output:

            # Ignore reasoning items and ordinary messages
            if item.type != "function_call":
                continue

            function_name = item.name
            arguments = json.loads(item.arguments)

            print(f"\nCalling tool: {function_name}")
            print(f"Arguments: {arguments}")

            # Find and execute the actual Python function
            function = available_functions.get(function_name)

            if function is None:
                result = {"error": f"Unknown function: {function_name}"}
            else:
                try:
                    result = function(**arguments)
                except Exception as e:
                    result = {"error": str(e)}

            print(f"Result: {result}")

            # Prepare function output for the LLM
            function_outputs.append({
                "type": "function_call_output",
                "call_id": item.call_id,
                "output": json.dumps(result)
            })

        # No function calls means the agent has finished
        if not function_outputs:
            print("\nAgent:", response.output_text)
            return

        # Send function results back to the LLM
        response = client.responses.create(
            model=MODEL,
            previous_response_id=response.id,
            input=function_outputs,
            tools=tools, 
            instructions=SYSTEM_PROMPT
        )

    print("\nAgent stopped: maximum iterations reached.")


# --------------------------------------------------
# 7. Run the Agent
# --------------------------------------------------

if __name__ == "__main__":

    user_input = "Where is my refund for order ORD101?"

    run_agent(user_input)