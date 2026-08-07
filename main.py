from src.rag.parser import extract_text
from src.rag.chunker import chunk_documents
from src.rag.embedding import generate_embeddings

def main():
    pages = extract_text("documents/Resume(altius).pdf")
    
    # for page in pages:
    #     print(f"Page number :{page.page_number}")
    #     print(page.text[:200])
    #     print("-"*50)
        
    chunks = chunk_documents(
        pages=pages,
        chunk_size=200,
        overlap=50
    )

    # for chunk in chunks:
    #     print(f"Chunk ID: {chunk.chunk_id}")
    #     print(f"Page: {chunk.page_number}")
    #     print(chunk.text)
    #     print("-" * 80)
    
    embeddings = generate_embeddings(chunks)
    
    for embedding in embeddings:
        print(f"chunk ID:{embedding.chunk_id}")
        print(f"embedding:{embedding.embedding}")
        print("-" * 50)
if __name__ == "__main__":
    main()