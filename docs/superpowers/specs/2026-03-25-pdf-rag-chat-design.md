# Chat with your PDFs — RAG Application Design

## Overview

A Streamlit web app that lets users upload one or more PDFs, ask natural language questions, and get accurate answers with citations (page numbers + quoted excerpts). Built with Python, ChromaDB, sentence-transformers, and the Claude API.

## Stack

- **UI**: Streamlit (chat components, sidebar, file uploader)
- **PDF parsing**: PyMuPDF (fitz)
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2, runs locally)
- **Vector store**: ChromaDB (embedded, no server)
- **LLM**: Claude API via `anthropic` SDK (Haiku default, Sonnet toggle)

## Project Structure

```
RAG/
├── app.py                  # Streamlit entry point + UI
├── rag/
│   ├── __init__.py
│   ├── pdf_parser.py       # PDF text extraction with page tracking
│   ├── chunker.py          # Fixed-size chunking with overlap
│   ├── embeddings.py       # Sentence-transformers wrapper
│   ├── vector_store.py     # ChromaDB operations (store, query)
│   └── qa.py               # Claude API Q&A with citation formatting
├── requirements.txt
├── .env.example            # ANTHROPIC_API_KEY=your-key-here
├── .gitignore
└── README.md
```

Each module has a single responsibility. The `rag/` package is framework-agnostic and could be reused with a different UI.

## Data Flow

### Ingestion

1. User uploads one or more PDFs via Streamlit sidebar
2. `pdf_parser.py` extracts text per page, producing `List[{text, page_num, filename}]`
3. `chunker.py` splits text into ~500-token (~2000 char) chunks with ~50-token overlap. Each chunk carries metadata: `{filename, page_num, chunk_index}`
4. `embeddings.py` encodes chunks using all-MiniLM-L6-v2 into vectors
5. `vector_store.py` stores vectors + metadata in a ChromaDB collection. One collection per session. New PDF uploads add to the existing collection.

### Query

1. User types a question in the chat input
2. `embeddings.py` encodes the question into a query vector
3. `vector_store.py` retrieves top-5 most similar chunks via cosine similarity. Overlapping duplicate chunks are deduplicated.
4. `qa.py` builds a prompt with retrieved chunks as numbered context references, then calls Claude (Haiku by default, Sonnet if toggled)
5. Claude responds with an answer, cited page numbers, and quoted excerpts
6. `app.py` renders the answer in the chat UI with a collapsible "Sources" section

## UI Layout

### Sidebar

- API key input field (pre-filled from `ANTHROPIC_API_KEY` env var if set)
- Model toggle: Haiku (default) / Sonnet
- PDF file uploader (accepts multiple files)
- List of uploaded PDFs with status indicators (processing / ready)
- "Clear all" button to reset session (drops collection, clears chat)

### Main Area

- Chat interface using `st.chat_message` / `st.chat_input`
- Each assistant response shows:
  - Answer text
  - Collapsible "Sources" section with filename, page number, and quoted excerpt per source

### States

- **No PDFs uploaded**: Welcome message with usage instructions
- **Processing**: Progress bar/spinner during extraction and embedding
- **Ready**: Chat input enabled for questions

## Claude Prompt Design

- System prompt instructs Claude to:
  - Answer based only on the provided context chunks
  - Cite sources with filename and page number
  - Include relevant direct quotes from the context
  - Say "I don't have enough information in the provided documents" when context is insufficient
- Context chunks are injected as numbered references so Claude can cite them by number

## API Key Handling

1. Check for `ANTHROPIC_API_KEY` environment variable (supports `.env` via `python-dotenv`)
2. If not found, user can paste key into sidebar input
3. If neither is provided, show warning and disable chat input

## Session Management

- Streamlit `session_state` holds: uploaded files list, ChromaDB collection reference, chat history
- Uploading new PDFs adds chunks to the existing collection (multi-PDF support)
- "Clear all" drops the ChromaDB collection and resets chat history

## Error Handling

- **Invalid/scanned PDFs** (no extractable text): User-friendly error message per file
- **Empty API key**: Sidebar warning, chat input disabled
- **API errors**: Displayed as error messages in chat, no app crash
- **Empty retrieval results**: Claude informed that no relevant context was found

## Dependencies

```
streamlit
anthropic
chromadb
sentence-transformers
PyMuPDF
python-dotenv
```

## Future Improvements (out of scope)

- Semantic/recursive chunking strategies
- OCR support for scanned PDFs
- Persistent storage across sessions
- PDF page viewer with highlighted citations
