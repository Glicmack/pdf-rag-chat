"""Split page text into fixed-size overlapping chunks."""


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 2000,
    overlap: int = 200,
) -> list[dict]:
    """Split extracted pages into chunks with overlap.

    Args:
        pages: Output from pdf_parser.extract_pages.
        chunk_size: Max characters per chunk.
        overlap: Character overlap between consecutive chunks.

    Returns:
        List of dicts with keys: text, page_num, filename, chunk_index.
    """
    all_chunks = []
    index = 0
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            all_chunks.append({
                "text": chunk_text,
                "page_num": page["page_num"],
                "filename": page["filename"],
                "chunk_index": index,
            })
            index += 1
            start += chunk_size - overlap
    return all_chunks
