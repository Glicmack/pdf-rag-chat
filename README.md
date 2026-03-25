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
