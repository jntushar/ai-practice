from openai import OpenAI, APIError
import json


MODEL = "gpt-6-luna"

COMPLAINT_SCHEMA = {
    "type": "object",
    "properties": {
        "categories": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": ["Billing", "Delivery", "Product", "Refund", "Other"]
            },
            "minItems": 1
        },
        "priority": {
            "type": "string",
            "enum": ["High", "Medium", "Low"]
        },
        "summary": {
            "type": "string"
        },
        "requires_human": {
            "type": "boolean"
        },
        "needs_clarification": {
            "type": "boolean"
        }
    },
    "required": [
        "categories",
        "priority",
        "summary",
        "requires_human",
        "needs_clarification"
    ],
    "additionalProperties": False
}


def get_prompt(complaint: str) -> str:
    return f"""
    You are a customer support complaint classifier.

    Analyze the following customer complaint.

    Follow these priority classification rules:

    HIGH:
    - Duplicate charges
    - Unauthorized transactions
    - Financial loss requiring urgent attention
    - Security-related account compromise

    MEDIUM:
    - Damaged or defective products
    - Delayed deliveries
    - Refund delays
    - Failed transactions without financial loss

    LOW:
    - General questions
    - Minor inconvenience
    - Non-urgent requests

    HUMAN ESCALATION RULES:
    - Set requires_human to true for financial loss, damaged or defective products, security issues, or complaints requiring manual investigation.
    - Set requires_human to false for routine delivery delays, general questions, and minor inconveniences.

    If multiple issues exist, use the highest applicable priority.

    NEEDS CLARIFICATION RULES:
    - Set needs_clarification to true when the complaint lacks information necessary to understand or resolve the issue.
    - Set it to false when sufficient information is available.
    - Do not invent missing details.
    - Do not automatically escalate every ambiguous complaint to a human.

    Customer complaint:
    {complaint}
    """


def classify_complaint(client: OpenAI, complaint: str) -> dict:
    response = client.responses.create(
        model=MODEL,
        input=get_prompt(complaint),
        text={
            "format": {
                "type": "json_schema",
                "name": "complaint_classification",
                "strict": True,
                "schema": COMPLAINT_SCHEMA
            }
        }
    )

    if response.status != "completed":
        raise RuntimeError(
            f"Model response was not completed: {response.status}"
        )

    if not response.output_text:
        raise RuntimeError("Model returned an empty response.")

    result = json.loads(response.output_text)
    result["categories"] = list(dict.fromkeys(result["categories"]))
    return result


def main():
    complaint = input("Enter customer complaint: ").strip()

    if not complaint:
        print("Error: Complaint cannot be empty.")
        return

    client = OpenAI()

    try:
        result = classify_complaint(client, complaint)
        print(json.dumps(result, indent=4))

    except APIError as error:
        print(f"OpenAI API error: {error}")

    except (RuntimeError, json.JSONDecodeError) as error:
        print(f"Processing error: {error}")


if __name__ == "__main__":
    main()