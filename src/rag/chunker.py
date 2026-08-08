from src.rag.models import Page, Chunk


def chunk_documents(
    pages: list[Page],
    chunk_size: int,
    overlap: int
) -> list[Chunk]:

    chunks = []
    chunk_id = 1

    for page in pages:

        start = 0

        while start < len(page.text):

            end = start + chunk_size
            text = page.text[start:end].strip()

            if text:
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        page_number=page.page_number,
                        text=text
                    )
                )

                chunk_id += 1

            start += chunk_size - overlap

    return chunks