from src.vectordb import VectorDB
from src.retriever import retrieve
from src.llm import generate_answer

def ask(query: str, db: VectorDB, k: int=3) -> str:
    results=retrieve(query=query, db=db, k=k)
    
    texts = []

    for chunk in results:
        texts.append(chunk.text)

    context = "\n\n".join(texts)
    
    answer = generate_answer(query=query, context=context)
    
    return answer