from openai import OpenAI


def generate_embedding(client: OpenAI, text: str, embedding_model: str) -> list[float]:
    """
    Generate an ambedding for a piece of text using OpenAI.
    """

    response = client.embeddings.create(
        model=embedding_model,
        input=text
    )
    return response.data[0].embedding
