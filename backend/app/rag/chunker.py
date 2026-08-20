from typing import List, Dict, Any


def chunk_pages(
    pages: List[Dict[str, Any]],
    document_id: str,
    company: str = "Unknown",
    document_type: str = "Financial Report",
    source: str = "",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Dict[str, Any]]:
    """
    Split extracted page texts into overlapping chunks while preserving metadata and page numbers.
    
    Each chunk contains:
    - chunk_id: Unique string identifier for the chunk
    - document_id: Identifier of the parent document
    - content: The extracted text chunk string
    - company: Company name associated with the document
    - document_type: Type of document (e.g. 10-K, 10-Q)
    - source: Source filename
    - page_number: Page number in original PDF
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly less than chunk_size")

    chunks = []
    chunk_index = 0

    for page_info in pages:
        page_num = page_info["page_number"]
        text = page_info["text"]

        if not text:
            continue

        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + chunk_size
            chunk_str = text[start:end].strip()

            if chunk_str:
                chunk_id = f"{document_id}_p{page_num}_c{chunk_index}"
                chunks.append({
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "content": chunk_str,
                    "company": company,
                    "document_type": document_type,
                    "source": source,
                    "page_number": page_num,
                })
                chunk_index += 1

            if end >= text_len:
                break
            start += (chunk_size - chunk_overlap)

    return chunks
