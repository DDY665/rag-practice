from src.vectordb import VectorDB
from sentence_transformers import SentenceTransformer

def retrieve(query:str, db:VectorDB, k: int=3):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    query_embedding = model.encode(query, convert_to_numpy=True).tolist()
    
    results = db.search(query_embedding,k)
    
    return results