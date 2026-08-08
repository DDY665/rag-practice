import os

from dotenv import load_dotenv
from groq import Groq


load_dotenv()


client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def generate_answer(
    query: str,
    context: str
) -> str:

    prompt = f"""
You are a question-answering assistant.

Answer the user's question using ONLY the provided context.

If the answer cannot be found in the context, say:
"I don't have enough information in the provided document."

Do not use outside knowledge.
Do not make up information.

Context:
{context}

Question:
{query}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content
  
"""{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1730241104,
  "model": "llama-3.3-70b-versatile",

  "choices": [
    {
      "index": 0,

      "message": {
        "role": "assistant",
        "content": "FAISS is a library for similarity search..."
      },

      "finish_reason": "stop"
    }
  ],

  "usage": {
    "prompt_tokens": 100,
    "completion_tokens": 50,
    "total_tokens": 150
  }
} """