from rag.chunker import chunk_pages


def test_short_text_single_chunk():
    pages = [{"text": "Short text.", "page_num": 1, "filename": "a.pdf"}]
    chunks = chunk_pages(pages, chunk_size=2000, overlap=200)
    assert len(chunks) == 1
    assert chunks[0]["text"] == "Short text."
    assert chunks[0]["page_num"] == 1
    assert chunks[0]["filename"] == "a.pdf"
    assert chunks[0]["chunk_index"] == 0


def test_long_text_multiple_chunks():
    long_text = "word " * 1000  # ~5000 chars
    pages = [{"text": long_text, "page_num": 3, "filename": "b.pdf"}]
    chunks = chunk_pages(pages, chunk_size=2000, overlap=200)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"]) <= 2000
        assert chunk["page_num"] == 3
        assert chunk["filename"] == "b.pdf"


def test_overlap_exists():
    long_text = "word " * 1000
    pages = [{"text": long_text, "page_num": 1, "filename": "c.pdf"}]
    chunks = chunk_pages(pages, chunk_size=2000, overlap=200)
    # The end of chunk 0 should overlap with start of chunk 1
    end_of_first = chunks[0]["text"][-200:]
    start_of_second = chunks[1]["text"][:200]
    assert end_of_first == start_of_second


def test_multiple_pages():
    pages = [
        {"text": "Page one text.", "page_num": 1, "filename": "d.pdf"},
        {"text": "Page two text.", "page_num": 2, "filename": "d.pdf"},
    ]
    chunks = chunk_pages(pages, chunk_size=2000, overlap=200)
    assert len(chunks) == 2
    assert chunks[0]["page_num"] == 1
    assert chunks[1]["page_num"] == 2


def test_chunk_index_increments():
    long_text = "word " * 1000
    pages = [{"text": long_text, "page_num": 1, "filename": "e.pdf"}]
    chunks = chunk_pages(pages, chunk_size=2000, overlap=200)
    for i, chunk in enumerate(chunks):
        assert chunk["chunk_index"] == i
