# tests/test_vector_store.py
import pytest
from rag.vector_store import VectorStore
from rag.embeddings import embed_texts


@pytest.fixture
def store():
    vs = VectorStore()
    yield vs
    vs.reset()


def test_add_and_query(store):
    chunks = [
        {"text": "Python is a programming language.", "page_num": 1, "filename": "a.pdf", "chunk_index": 0},
        {"text": "The weather is sunny today.", "page_num": 2, "filename": "a.pdf", "chunk_index": 1},
    ]
    store.add_chunks(chunks)
    results = store.query("What programming language?", top_k=1)
    assert len(results) == 1
    assert "Python" in results[0]["text"]
    assert results[0]["page_num"] == 1


def test_query_returns_metadata(store):
    chunks = [
        {"text": "Machine learning overview.", "page_num": 5, "filename": "ml.pdf", "chunk_index": 0},
    ]
    store.add_chunks(chunks)
    results = store.query("machine learning", top_k=1)
    assert results[0]["filename"] == "ml.pdf"
    assert results[0]["page_num"] == 5


def test_reset_clears_data(store):
    chunks = [
        {"text": "Some content.", "page_num": 1, "filename": "x.pdf", "chunk_index": 0},
    ]
    store.add_chunks(chunks)
    store.reset()
    results = store.query("content", top_k=1)
    assert len(results) == 0


def test_multi_pdf_query(store):
    chunks = [
        {"text": "Revenue grew 20% year over year.", "page_num": 1, "filename": "finance.pdf", "chunk_index": 0},
        {"text": "The API uses REST endpoints.", "page_num": 3, "filename": "tech.pdf", "chunk_index": 1},
    ]
    store.add_chunks(chunks)
    results = store.query("financial performance", top_k=1)
    assert results[0]["filename"] == "finance.pdf"
