import faiss
import numpy as np

from src.rag.models import EmbeddedChunk


class VectorDB:

    def __init__(self, dimension: int = 384):
        self.index = faiss.IndexFlatL2(dimension)
        self.chunks: list[EmbeddedChunk] = []

    def add(self, chunk: EmbeddedChunk):

        vector = np.array(
            [chunk.embedding],
            dtype=np.float32
        )

        self.index.add(vector)
        self.chunks.append(chunk)

    def add_all(self, chunks: list[EmbeddedChunk]):

        vectors = np.array(
            [chunk.embedding for chunk in chunks],
            dtype=np.float32
        )

        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(
        self,
        query_embedding: list[float],
        k: int = 3
    ):

        query = np.array(
            [query_embedding],
            dtype=np.float32
        )

        distances, indices = self.index.search(
            query,
            k
        )

        results = []

        for index in indices[0]:

            if index != -1:
                results.append(
                    self.chunks[index]
                )

        return results