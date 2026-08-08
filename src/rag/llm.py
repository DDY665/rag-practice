import os

from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def generate_answers(query:str, context: str) -> str:
    System_Prompt=f"""
    Answer the user's question using only the provided context.
    Context:
    {context}
    
    Question:
    {query}
    
    Also structure the response in the following way
    Question:
    Answer:
     
    If the answer cannot be found in the context, say:
    "I don't have enough information in the provided document."
    """
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role":"user",
                "content":System_Prompt
            }
        ],
        temperature=0
    )
    
    return response.choices[0].message.context

"""
Actual raw response
{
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
}
"""