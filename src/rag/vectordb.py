from src.parser import extract_text
from src.chunker import chunk_documents
from src.embedding import generate_embeddings
from src.vectordb import VectorDB
from src.pipeline import ask


def main():

    # 1. Load document
    pages = extract_text(
        "documents/Resume(altius).pdf"
    )

    # 2. Chunk document
    chunks = chunk_documents(
        pages=pages,
        chunk_size=300,
        overlap=50
    )

    # 3. Generate embeddings
    embedded_chunks = generate_embeddings(chunks)

    # 4. Store embeddings in FAISS
    db = VectorDB()
    db.add_all(embedded_chunks)

    # 5. Ask questions
    while True:

        query = input("\nAsk a question (or type 'exit'): ")

        if query.lower() == "exit":
            break

        answer = ask(
            query=query,
            db=db,
            k=3
        )

        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    main()