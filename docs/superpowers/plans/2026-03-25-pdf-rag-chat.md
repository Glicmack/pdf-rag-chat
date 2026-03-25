# Chat with your PDFs — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Streamlit web app that lets users upload PDFs, ask natural language questions, and get answers with page-number citations and quoted excerpts.

**Architecture:** Modular Python package (`rag/`) with single-responsibility modules for PDF parsing, chunking, embeddings, vector storage, and Q&A. Streamlit `app.py` wires them together. ChromaDB runs embedded (no server). Embeddings are local via sentence-transformers.

**Tech Stack:** Python, Streamlit, PyMuPDF, sentence-transformers (all-MiniLM-L6-v2), ChromaDB, Anthropic SDK, python-dotenv

---

## File Map

| File | Responsibility |
|------|---------------|
| `requirements.txt` | Pin all dependencies |
| `.env.example` | Template for API key |
| `.gitignore` | Python/env/chroma ignores |
| `rag/__init__.py` | Package marker |
| `rag/pdf_parser.py` | Extract text from PDF pages → `List[dict]` |
| `rag/chunker.py` | Split page text into fixed-size overlapping chunks |
| `rag/embeddings.py` | Encode text to vectors via sentence-transformers |
| `rag/vector_store.py` | ChromaDB add/query/reset operations |
| `rag/qa.py` | Build prompt, call Claude, parse cited response |
| `app.py` | Streamlit UI: sidebar, chat, state management |
| `tests/test_pdf_parser.py` | Tests for PDF parsing |
| `tests/test_chunker.py` | Tests for chunking |
| `tests/test_vector_store.py` | Tests for vector store |
| `tests/test_qa.py` | Tests for Q&A prompt building |
| `README.md` | Setup instructions, screenshots, usage |

---

## Chunk 1: Project Setup & Core Modules

### Task 1: Project scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `rag/__init__.py`

- [ ] **Step 1: Create requirements.txt**

```
streamlit>=1.31.0
anthropic>=0.42.0
chromadb>=0.4.22
sentence-transformers>=2.2.2
PyMuPDF>=1.23.0
python-dotenv>=1.0.0
pytest>=8.0.0
```

- [ ] **Step 2: Create .env.example**

```
ANTHROPIC_API_KEY=your-api-key-here
```

- [ ] **Step 3: Create .gitignore**

```
__pycache__/
*.pyc
.env
venv/
.venv/
chroma_data/
*.egg-info/
dist/
build/
.pytest_cache/
```

- [ ] **Step 4: Create rag/__init__.py**

Empty file — package marker.

- [ ] **Step 5: Create virtual environment and install dependencies**

Run: `python -m venv venv && source venv/Scripts/activate && pip install -r requirements.txt`
Expected: All packages install successfully.

- [ ] **Step 6: Commit**

```bash
git init
git add requirements.txt .env.example .gitignore rag/__init__.py
git commit -m "chore: project scaffolding with dependencies"
```

---

### Task 2: PDF Parser

**Files:**
- Create: `rag/pdf_parser.py`
- Create: `tests/test_pdf_parser.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pdf_parser.py
import os
import fitz  # PyMuPDF
import pytest
from rag.pdf_parser import extract_pages


@pytest.fixture
def sample_pdf(tmp_path):
    """Create a minimal PDF with 2 pages for testing."""
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Page one content here.")
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Page two content here.")
    path = tmp_path / "test.pdf"
    doc.save(str(path))
    doc.close()
    return path


def test_extract_pages_returns_list_of_dicts(sample_pdf):
    result = extract_pages(sample_pdf, filename="test.pdf")
    assert isinstance(result, list)
    assert len(result) == 2
    for item in result:
        assert "text" in item
        assert "page_num" in item
        assert "filename" in item


def test_extract_pages_content(sample_pdf):
    result = extract_pages(sample_pdf, filename="test.pdf")
    assert "Page one content" in result[0]["text"]
    assert result[0]["page_num"] == 1
    assert result[0]["filename"] == "test.pdf"
    assert "Page two content" in result[1]["text"]
    assert result[1]["page_num"] == 2


def test_extract_pages_skips_empty_pages(tmp_path):
    doc = fitz.open()
    doc.new_page()  # empty page
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Has content.")
    path = tmp_path / "empty.pdf"
    doc.save(str(path))
    doc.close()
    result = extract_pages(path, filename="empty.pdf")
    assert len(result) == 1
    assert result[0]["page_num"] == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_pdf_parser.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rag.pdf_parser'`

- [ ] **Step 3: Write implementation**

```python
# rag/pdf_parser.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_pdf_parser.py -v`
Expected: All 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add rag/pdf_parser.py tests/test_pdf_parser.py
git commit -m "feat: PDF text extraction with page tracking"
```

---

### Task 3: Chunker

**Files:**
- Create: `rag/chunker.py`
- Create: `tests/test_chunker.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_chunker.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_chunker.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write implementation**

```python
# rag/chunker.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_chunker.py -v`
Expected: All 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add rag/chunker.py tests/test_chunker.py
git commit -m "feat: fixed-size text chunking with overlap"
```

---

### Task 4: Embeddings

**Files:**
- Create: `rag/embeddings.py`

- [ ] **Step 1: Write implementation**

No unit tests for this module — it's a thin wrapper around sentence-transformers. Testing it would just test the library. We'll integration-test it through the vector store tests.

```python
# rag/embeddings.py
"""Sentence-transformers embedding wrapper."""
from sentence_transformers import SentenceTransformer

_model = None


def get_model() -> SentenceTransformer:
    """Lazy-load the embedding model (singleton)."""
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Encode a list of texts into embedding vectors.

    Args:
        texts: List of strings to embed.

    Returns:
        List of embedding vectors.
    """
    model = get_model()
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    """Encode a single query string.

    Args:
        query: The question to embed.

    Returns:
        Single embedding vector.
    """
    model = get_model()
    embedding = model.encode(query, show_progress_bar=False)
    return embedding.tolist()
```

- [ ] **Step 2: Commit**

```bash
git add rag/embeddings.py
git commit -m "feat: sentence-transformers embedding wrapper"
```

---

### Task 5: Vector Store

**Files:**
- Create: `rag/vector_store.py`
- Create: `tests/test_vector_store.py`

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_vector_store.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write implementation**

```python
# rag/vector_store.py
"""ChromaDB vector store for chunk storage and retrieval."""
import uuid

import chromadb

from rag.embeddings import embed_texts, embed_query


class VectorStore:
    """Manages a ChromaDB collection for storing and querying chunks."""

    def __init__(self):
        self._client = chromadb.Client()
        self._collection_name = f"rag_{uuid.uuid4().hex[:8]}"
        self._collection = self._client.create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[dict]) -> None:
        """Add chunks with embeddings to the collection.

        Args:
            chunks: List of dicts with keys: text, page_num, filename, chunk_index.
        """
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        embeddings = embed_texts(texts)
        ids = [f"chunk_{i}_{uuid.uuid4().hex[:6]}" for i in range(len(chunks))]
        metadatas = [
            {
                "page_num": c["page_num"],
                "filename": c["filename"],
                "chunk_index": c["chunk_index"],
            }
            for c in chunks
        ]
        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    def query(self, question: str, top_k: int = 5) -> list[dict]:
        """Query the collection for the most relevant chunks.

        Args:
            question: The user's question.
            top_k: Number of results to return.

        Returns:
            List of dicts with keys: text, page_num, filename, distance.
        """
        count = self._collection.count()
        if count == 0:
            return []
        query_embedding = embed_query(question)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
        )
        output = []
        seen_texts = set()
        for i in range(len(results["ids"][0])):
            text = results["documents"][0][i]
            if text in seen_texts:
                continue
            seen_texts.add(text)
            output.append({
                "text": text,
                "page_num": results["metadatas"][0][i]["page_num"],
                "filename": results["metadatas"][0][i]["filename"],
                "distance": results["distances"][0][i] if results.get("distances") else None,
            })
        return output

    def reset(self) -> None:
        """Delete the collection and create a fresh one."""
        self._client.delete_collection(self._collection_name)
        self._collection_name = f"rag_{uuid.uuid4().hex[:8]}"
        self._collection = self._client.create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_vector_store.py -v`
Expected: All 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add rag/vector_store.py tests/test_vector_store.py
git commit -m "feat: ChromaDB vector store with add, query, reset"
```

---

## Chunk 2: Q&A Module & Streamlit App

### Task 6: Q&A Module

**Files:**
- Create: `rag/qa.py`
- Create: `tests/test_qa.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_qa.py
from rag.qa import build_prompt


def test_build_prompt_includes_context():
    chunks = [
        {"text": "Python was created by Guido.", "page_num": 1, "filename": "lang.pdf"},
        {"text": "Python 3 released in 2008.", "page_num": 5, "filename": "lang.pdf"},
    ]
    system, user = build_prompt("Who created Python?", chunks)
    assert "lang.pdf" in system or "lang.pdf" in user
    assert "Page 1" in user or "page 1" in user.lower()
    assert "Python was created by Guido" in user
    assert "Who created Python?" in user


def test_build_prompt_no_context():
    system, user = build_prompt("Random question?", [])
    assert "no relevant context" in user.lower() or "no context" in system.lower()


def test_build_prompt_multi_pdf():
    chunks = [
        {"text": "Revenue was $1M.", "page_num": 2, "filename": "finance.pdf"},
        {"text": "API uses REST.", "page_num": 1, "filename": "tech.pdf"},
    ]
    system, user = build_prompt("Tell me about revenue.", chunks)
    assert "finance.pdf" in user
    assert "tech.pdf" in user
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_qa.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write implementation**

```python
# rag/qa.py
"""Build prompts and call Claude for question answering."""
import anthropic


SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided document excerpts.

Rules:
- Answer ONLY based on the provided context. Do not use outside knowledge.
- Cite your sources using the format: (filename, Page N)
- Include relevant direct quotes from the context to support your answer.
- If the context does not contain enough information, say: "I don't have enough information in the provided documents to answer this question."
- Be concise and accurate."""


def build_prompt(question: str, chunks: list[dict]) -> tuple[str, str]:
    """Build system and user prompts for Claude.

    Args:
        question: The user's question.
        chunks: Retrieved context chunks with text, page_num, filename.

    Returns:
        Tuple of (system_prompt, user_message).
    """
    if not chunks:
        user_msg = f"Question: {question}\n\nNo relevant context was found in the uploaded documents."
        return SYSTEM_PROMPT, user_msg

    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"[Source {i}] {chunk['filename']}, Page {chunk['page_num']}:\n{chunk['text']}"
        )
    context_block = "\n\n".join(context_parts)
    user_msg = f"Context:\n{context_block}\n\nQuestion: {question}"
    return SYSTEM_PROMPT, user_msg


def ask(
    question: str,
    chunks: list[dict],
    api_key: str,
    model: str = "claude-haiku-4-5-20251001",
) -> str:
    """Send a question with context to Claude and return the response.

    Args:
        question: The user's question.
        chunks: Retrieved context chunks.
        api_key: Anthropic API key.
        model: Claude model ID to use.

    Returns:
        Claude's response text.
    """
    system, user_msg = build_prompt(question, chunks)
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": user_msg}],
    )
    return response.content[0].text
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_qa.py -v`
Expected: All 3 tests PASS (only tests `build_prompt`, not `ask`).

- [ ] **Step 5: Commit**

```bash
git add rag/qa.py tests/test_qa.py
git commit -m "feat: Q&A prompt builder and Claude API caller"
```

---

### Task 7: Streamlit App

**Files:**
- Create: `app.py`

- [ ] **Step 1: Write the Streamlit app**

```python
# app.py
"""Chat with your PDFs — Streamlit RAG application."""
import streamlit as st
from dotenv import load_dotenv
import os

from rag.pdf_parser import extract_pages
from rag.chunker import chunk_pages
from rag.vector_store import VectorStore
from rag.qa import ask

load_dotenv()

MODELS = {
    "Haiku (fast, cheap)": "claude-haiku-4-5-20251001",
    "Sonnet (balanced)": "claude-sonnet-4-6-20250527",
}

st.set_page_config(page_title="Chat with your PDFs", page_icon="📄", layout="wide")
st.title("Chat with your PDFs")

# --- Session state init ---
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

# --- Sidebar ---
with st.sidebar:
    st.header("Settings")

    # API key
    env_key = os.getenv("ANTHROPIC_API_KEY", "")
    api_key = st.text_input(
        "Anthropic API Key",
        value=env_key,
        type="password",
        help="Set ANTHROPIC_API_KEY in .env or paste here.",
    )

    # Model toggle
    model_label = st.radio("Model", list(MODELS.keys()), index=0)
    model_id = MODELS[model_label]

    st.divider()

    # PDF upload
    st.header("Upload PDFs")
    uploaded = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True,
    )

    # Process new uploads
    if uploaded:
        new_files = [
            f for f in uploaded
            if f.name not in st.session_state.uploaded_files
        ]
        if new_files:
            for pdf_file in new_files:
                with st.spinner(f"Processing {pdf_file.name}..."):
                    # Save to temp file for PyMuPDF
                    import tempfile
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(pdf_file.read())
                        tmp_path = tmp.name

                    pages = extract_pages(tmp_path, filename=pdf_file.name)
                    if not pages:
                        st.warning(f"No text found in {pdf_file.name}. It may be scanned/image-based.")
                        continue
                    chunks = chunk_pages(pages)
                    st.session_state.vector_store.add_chunks(chunks)
                    st.session_state.uploaded_files.append(pdf_file.name)

                    os.unlink(tmp_path)

    # Show uploaded files
    if st.session_state.uploaded_files:
        st.subheader("Loaded documents")
        for name in st.session_state.uploaded_files:
            st.write(f"✅ {name}")

    # Clear button
    if st.session_state.uploaded_files:
        if st.button("Clear all"):
            st.session_state.vector_store.reset()
            st.session_state.chat_history = []
            st.session_state.uploaded_files = []
            st.rerun()

# --- Main chat area ---
if not api_key:
    st.warning("Please enter your Anthropic API key in the sidebar to start chatting.")
elif not st.session_state.uploaded_files:
    st.info("Upload one or more PDF files in the sidebar to get started. Ask any question and get answers with citations.")
else:
    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📚 Sources"):
                    for src in msg["sources"]:
                        st.markdown(f"**{src['filename']}**, Page {src['page_num']}")
                        st.markdown(f"> {src['text'][:300]}{'...' if len(src['text']) > 300 else ''}")
                        st.divider()

    # Chat input
    if question := st.chat_input("Ask a question about your documents..."):
        # Show user message
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                chunks = st.session_state.vector_store.query(question, top_k=5)
                try:
                    answer = ask(
                        question=question,
                        chunks=chunks,
                        api_key=api_key,
                        model=model_id,
                    )
                    st.markdown(answer)

                    # Show sources
                    if chunks:
                        with st.expander("📚 Sources"):
                            for src in chunks:
                                st.markdown(f"**{src['filename']}**, Page {src['page_num']}")
                                st.markdown(f"> {src['text'][:300]}{'...' if len(src['text']) > 300 else ''}")
                                st.divider()

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": chunks,
                    })

                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_msg,
                    })
```

- [ ] **Step 2: Smoke test the app**

Run: `streamlit run app.py`
Expected: App opens in browser, sidebar shows settings and upload area, main area shows info message.

- [ ] **Step 3: Commit**

```bash
git add app.py
git commit -m "feat: Streamlit chat UI with sidebar and PDF upload"
```

---

### Task 8: README & Final Polish

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README**

```markdown
# Chat with your PDFs

A RAG (Retrieval-Augmented Generation) application that lets you upload PDF documents and ask questions about them. Get accurate answers with page-number citations and quoted excerpts.

## Features

- Upload multiple PDFs and ask questions across all of them
- Answers include citations with filename, page number, and quoted excerpts
- Toggle between Claude Haiku (fast/cheap) and Sonnet (higher quality)
- Local embeddings via sentence-transformers — no extra API costs
- ChromaDB vector store — no external database needed

## Tech Stack

- **Python** + **Streamlit** for the web interface
- **PyMuPDF** for PDF text extraction
- **sentence-transformers** (all-MiniLM-L6-v2) for local embeddings
- **ChromaDB** for vector storage and similarity search
- **Claude API** (Anthropic) for question answering

## Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/YOUR_USERNAME/pdf-rag-chat.git
   cd pdf-rag-chat
   ```

2. Create a virtual environment and install dependencies:

   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Set your API key:

   ```bash
   cp .env.example .env
   # Edit .env and add your Anthropic API key
   ```

   Or paste it directly in the app sidebar.

4. Run the app:

   ```bash
   streamlit run app.py
   ```

## Usage

1. Enter your Anthropic API key (sidebar or .env)
2. Upload one or more PDF files
3. Ask questions in the chat input
4. View answers with source citations

## How It Works

1. **PDF Parsing** — Extracts text from each page using PyMuPDF
2. **Chunking** — Splits text into ~2000-character chunks with overlap
3. **Embedding** — Encodes chunks using sentence-transformers
4. **Storage** — Stores vectors in ChromaDB for similarity search
5. **Retrieval** — Finds the top 5 most relevant chunks for each question
6. **Generation** — Claude generates an answer using only the retrieved context

## Running Tests

```bash
python -m pytest tests/ -v
```

## License

MIT
```

- [ ] **Step 2: Run full test suite**

Run: `python -m pytest tests/ -v`
Expected: All tests pass.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: add README with setup and usage instructions"
```
