import re
from pathlib import Path
from typing import List, Dict, Any
from pypdf import PdfReader


def clean_text(text: str) -> str:
    """
    Clean and normalize raw extracted PDF text.
    Strips non-printable control characters and redundant whitespace without destroying financial figures or tables.
    """
    if not text:
        return ""

    # Replace carriage returns, newlines, and tabs with a single space
    text = re.sub(r'[\r\n\t]+', ' ', text)
    # Remove null characters and non-printable control characters
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
    # Collapse multiple spaces into a single space
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def extract_pages_from_pdf(pdf_path: Path) -> List[Dict[str, Any]]:
    """
    Extract page-by-page text from a PDF file preserving 1-indexed page numbers.
    
    Raises:
    - FileNotFoundError: If the specified PDF file path does not exist.
    - RuntimeError: If PDF parsing fails due to corruption or structural read errors.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF extraction failure: File not found at '{pdf_path}'")

    try:
        reader = PdfReader(pdf_path)
    except Exception as e:
        raise RuntimeError(f"PDF extraction failure: Unable to parse PDF structure: {e}") from e

    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
            cleaned = clean_text(raw_text)
            if cleaned:
                pages.append({
                    "page_number": idx,
                    "text": cleaned,
                })
        except Exception as err:
            # Handle single page read error gracefully
            print(f"  [Warning] Failed to extract text from page {idx} of {pdf_path.name}: {err}")
            continue

    if not pages:
        print(f"  [Warning] No text content extracted from {pdf_path.name}")

    return pages
