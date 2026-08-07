import pymupdf as pdf
from src.models import Page


def extract_text(pdf_path:str) -> list[Page]:
    document = pdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text()
        
        pages.append(
            Page(
                page_number = page_number,
                text=text.strip()
            )
        )
    document.close()

    return pages
    