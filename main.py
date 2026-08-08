from src.rag.parser import extract_text
from src.rag.chunker import chunk_documents
from src.rag.embedding import generate_embeddings
from src.rag.vectordb import VectorDB
from src.rag.pipeline import ask


def main():

    pages = extract_text(
        "documents/Resume(altius).pdf"
    )

    print(f"Loaded {len(pages)} pages")

    chunks = chunk_documents(
        pages=pages,
        chunk_size=300,
        overlap=50
    )

    print(f"Created {len(chunks)} chunks")

    embedded_chunks = generate_embeddings(chunks)

    print(f"Generated {len(embedded_chunks)} embeddings")

    db = VectorDB()

    db.add_all(embedded_chunks)

    print(f"Stored {len(embedded_chunks)} vectors in FAISS")

    print("\nRAG is ready.")
    print("Type 'exit' to quit.")

    while True:

        query = input("\nYou: ")

        if query.lower() == "exit":
            break

        answer = ask(
            query=query,
            db=db,
            k=3
        )

        print("\nAI:")
        print(answer)


if __name__ == "__main__":
    main()