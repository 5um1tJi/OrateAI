import os
from dotenv import load_dotenv
from groq import Groq

from src.graph.nodes import GRAMMAR_SCHEMA

load_dotenv(override=True)

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

response_format = {
    "type": "json_schema",
    "json_schema": {
        "name": "grammar_evaluation",
        "strict": True,
        "schema": GRAMMAR_SCHEMA
    }
}

messages = [
    {
        "role": "system",
        "content": """
        You are an expert English grammar evaluator.

        Evaluate only:
        - Subject-verb agreement
        - Tenses
        - Articles and prepositions
        - Pronouns
        - Singular/plural
        - Sentence construction

        Do not invent grammatical mistakes.
        Give a score between 0 and 100.
        Keep explanations concise.
        Follow the supplied response schema.
        """
    },
    {
        "role": "user",
        "content": """
        Evaluate this transcript:

        I think artificial intelligence are very useful
        because it help people to complete their work faster.
        It can also help students understand difficult topics.
        """
    }
]

for attempt in range(1, 4):
    print(f"\nATTEMPT {attempt}")
    print("-" * 40)

    try:
        response = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            messages=messages,
            temperature=0.2,
            max_tokens=1500,
            response_format=response_format
        )

        print(response.choices[0].message.content)

    except Exception as e:
        print(type(e).__name__, str(e))

        print("Request ID:", getattr(e, "request_id", None))

        if hasattr(e, "response") and e.response is not None:
            print(
                "Response Request ID:",
                e.response.headers.get("x-request-id")
            )

        print("Error Body:", getattr(e, "body", None))