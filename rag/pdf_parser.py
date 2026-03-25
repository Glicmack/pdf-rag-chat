"""Extract text from PDF files page by page."""
from pathlib import Path
from typing import Union

import fitz  # PyMuPDF


def extract_pages(
    pdf_path: Union[str, Path], filename: str
) -> list[dict]:
    """Extract text from each page of a PDF.

    Args:
        pdf_path: Path to the PDF file.
        filename: Display name for citations.

    Returns:
        List of dicts with keys: text, page_num, filename.
        Pages with no extractable text are skipped.
    """
    pages = []
    doc = fitz.open(str(pdf_path))
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if text:
            pages.append({
                "text": text,
                "page_num": page_num,
                "filename": filename,
            })
    doc.close()
    return pages
