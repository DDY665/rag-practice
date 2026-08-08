from src.rag.vectordb import VectorDB
from src.rag.embedding import model


def retrieve(
    query: str,
    db: VectorDB,
    k: int = 3
):

    query_embedding = model.encode(
        query,
        convert_to_numpy=True
    ).tolist()

    results = db.search(
        query_embedding,
        k
    )

    return results