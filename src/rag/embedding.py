from sentence_transformers import SentenceTransformer
from src.rag.models import EmbeddedChunk, Chunk


model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_embeddings(
    chunks: list[Chunk]
) -> list[EmbeddedChunk]:

    embedded_chunks = []

    for chunk in chunks:

        embedding = model.encode(
            chunk.text,
            convert_to_numpy=True
        ).tolist()

        embedded_chunks.append(
            EmbeddedChunk(
                chunk_id=chunk.chunk_id,
                page_number=chunk.page_number,
                text=chunk.text,
                embedding=embedding
            )
        )

    return embedded_chunks