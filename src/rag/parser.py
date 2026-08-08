import pymupdf as pdf
from src.rag.models import Page


def extract_text(pdf_path: str) -> list[Page]:

    pages = []

    with pdf.open(pdf_path) as document:

        for page_number, page in enumerate(document, start=1):

            text = page.get_text()

            pages.append(
                Page(
                    page_number=page_number,
                    text=text.strip()
                )
            )

    return pages