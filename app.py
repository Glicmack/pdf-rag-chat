# app.py
"""Chat with your PDFs — Streamlit RAG application."""
import streamlit as st
from dotenv import load_dotenv
import os
import time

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

# --- Custom CSS ---
st.markdown("""
<style>
/* ===== IMPORTS ===== */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ===== ANIMATIONS ===== */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes pulse {
    0%, 100% { opacity: 0.6; }
    50% { opacity: 1; }
}

@keyframes typing {
    0%, 80%, 100% { transform: scale(0); opacity: 0.4; }
    40% { transform: scale(1); opacity: 1; }
}

@keyframes slideInLeft {
    from { opacity: 0; transform: translateX(-20px); }
    to { opacity: 1; transform: translateX(0); }
}

@keyframes shimmer {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

@keyframes borderGlow {
    0%, 100% { border-color: rgba(108, 99, 255, 0.3); }
    50% { border-color: rgba(108, 99, 255, 0.6); }
}

/* ===== GLOBAL ===== */
.stApp {
    font-family: 'Inter', sans-serif;
}

/* Custom scrollbar */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: rgba(255, 255, 255, 0.02);
}
::-webkit-scrollbar-thumb {
    background: rgba(108, 99, 255, 0.3);
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(108, 99, 255, 0.5);
}

/* ===== HEADER ===== */
.gradient-header {
    text-align: center;
    padding: 1rem 0 0.5rem 0;
    animation: fadeIn 0.8s ease-out;
}

.gradient-header h1 {
    font-size: 2.5rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6C63FF, #A78BFA, #818CF8, #6C63FF);
    background-size: 300% 300%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: gradientShift 6s ease infinite;
    margin-bottom: 0.25rem;
    text-shadow: 0 0 30px rgba(108, 99, 255, 0.15);
}

.gradient-header p {
    color: rgba(250, 250, 250, 0.5);
    font-size: 0.95rem;
    font-weight: 300;
    letter-spacing: 0.02em;
}

/* ===== SIDEBAR ===== */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #12141F 0%, #0E1117 100%);
    border-right: 1px solid rgba(108, 99, 255, 0.15);
}

section[data-testid="stSidebar"] .stMarkdown h2 {
    color: #A78BFA;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600;
    margin-top: 1rem;
}

/* Sidebar logo section */
.sidebar-brand {
    text-align: center;
    padding: 1rem 0;
    margin-bottom: 0.5rem;
    border-bottom: 1px solid rgba(108, 99, 255, 0.1);
    animation: fadeIn 0.6s ease-out;
}

.sidebar-brand .logo {
    font-size: 2rem;
    margin-bottom: 0.25rem;
}

.sidebar-brand .name {
    font-size: 0.8rem;
    color: rgba(250, 250, 250, 0.4);
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* File upload zone */
section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    animation: fadeIn 0.5s ease-out;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    border: 2px dashed rgba(108, 99, 255, 0.3);
    border-radius: 12px;
    background: rgba(108, 99, 255, 0.03);
    transition: all 0.3s ease;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] section:hover {
    border-color: rgba(108, 99, 255, 0.6);
    background: rgba(108, 99, 255, 0.06);
    box-shadow: 0 0 20px rgba(108, 99, 255, 0.1);
}

/* Document chips */
.doc-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.4rem 0.75rem;
    background: linear-gradient(135deg, rgba(108, 99, 255, 0.12), rgba(167, 139, 250, 0.08));
    border: 1px solid rgba(108, 99, 255, 0.2);
    border-radius: 20px;
    font-size: 0.8rem;
    color: #C4B5FD;
    margin: 0.2rem 0;
    animation: slideInLeft 0.4s ease-out;
    transition: all 0.2s ease;
}

.doc-chip:hover {
    background: linear-gradient(135deg, rgba(108, 99, 255, 0.2), rgba(167, 139, 250, 0.15));
    transform: translateX(2px);
}

.doc-chip .icon {
    font-size: 0.75rem;
}

/* Doc count badge */
.doc-count-badge {
    display: inline-block;
    background: linear-gradient(135deg, #6C63FF, #A78BFA);
    color: white;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 0.15rem 0.5rem;
    border-radius: 10px;
    margin-left: 0.5rem;
    vertical-align: middle;
}

/* Radio buttons as pills */
div[data-testid="stRadio"] > div {
    display: flex;
    gap: 0.5rem;
}

div[data-testid="stRadio"] > div > label {
    background: rgba(108, 99, 255, 0.08);
    border: 1px solid rgba(108, 99, 255, 0.2);
    border-radius: 20px;
    padding: 0.4rem 1rem;
    font-size: 0.85rem;
    transition: all 0.3s ease;
    cursor: pointer;
}

div[data-testid="stRadio"] > div > label:hover {
    background: rgba(108, 99, 255, 0.15);
    border-color: rgba(108, 99, 255, 0.4);
}

div[data-testid="stRadio"] > div > label[data-checked="true"],
div[data-testid="stRadio"] > div > label:has(input:checked) {
    background: linear-gradient(135deg, rgba(108, 99, 255, 0.25), rgba(167, 139, 250, 0.2));
    border-color: #6C63FF;
    box-shadow: 0 0 12px rgba(108, 99, 255, 0.2);
}

/* Clear all button */
.stButton > button {
    border-radius: 8px;
    font-weight: 500;
    transition: all 0.3s ease;
    border: 1px solid rgba(255, 100, 100, 0.3);
    color: #ff6b6b;
    background: rgba(255, 100, 100, 0.05);
}

.stButton > button:hover {
    background: rgba(255, 100, 100, 0.15);
    border-color: rgba(255, 100, 100, 0.5);
    box-shadow: 0 0 15px rgba(255, 100, 100, 0.1);
    transform: translateY(-1px);
}

/* ===== CHAT MESSAGES ===== */
[data-testid="stChatMessage"] {
    animation: fadeInUp 0.4s ease-out;
    border-radius: 16px;
    margin-bottom: 1rem;
    border: none;
}

/* User messages */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: linear-gradient(135deg, rgba(108, 99, 255, 0.12), rgba(108, 99, 255, 0.06));
    border: 1px solid rgba(108, 99, 255, 0.15);
}

/* Assistant messages */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background: linear-gradient(135deg, rgba(26, 29, 41, 0.8), rgba(20, 22, 33, 0.9));
    border: 1px solid rgba(108, 99, 255, 0.08);
    animation: fadeInUp 0.4s ease-out, borderGlow 3s ease-in-out infinite;
}

/* Chat input */
[data-testid="stChatInput"] {
    border-radius: 16px;
    overflow: hidden;
}

[data-testid="stChatInput"] textarea {
    border-radius: 16px;
    border: 1px solid rgba(108, 99, 255, 0.2);
    background: rgba(14, 17, 23, 0.8);
    transition: all 0.3s ease;
    font-family: 'Inter', sans-serif;
}

[data-testid="stChatInput"] textarea:focus {
    border-color: rgba(108, 99, 255, 0.5);
    box-shadow: 0 0 20px rgba(108, 99, 255, 0.1);
}

/* ===== SOURCE CARDS ===== */
.streamlit-expanderHeader {
    background: rgba(108, 99, 255, 0.05);
    border-radius: 10px;
    border: 1px solid rgba(108, 99, 255, 0.1);
    transition: all 0.3s ease;
    font-size: 0.9rem;
}

.streamlit-expanderHeader:hover {
    background: rgba(108, 99, 255, 0.1);
    border-color: rgba(108, 99, 255, 0.25);
}

.streamlit-expanderContent {
    background: rgba(14, 17, 23, 0.6);
    border-radius: 0 0 10px 10px;
    border: 1px solid rgba(108, 99, 255, 0.08);
    border-top: none;
    animation: fadeIn 0.3s ease-out;
}

/* Source card items */
.source-card {
    background: linear-gradient(135deg, rgba(108, 99, 255, 0.06), rgba(26, 29, 41, 0.8));
    border: 1px solid rgba(108, 99, 255, 0.12);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.6rem;
    transition: all 0.3s ease;
    animation: fadeInUp 0.3s ease-out;
}

.source-card:hover {
    transform: translateY(-2px);
    border-color: rgba(108, 99, 255, 0.3);
    box-shadow: 0 4px 15px rgba(108, 99, 255, 0.08);
}

.source-card .source-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.4rem;
}

.source-card .source-file {
    color: #A78BFA;
    font-weight: 600;
    font-size: 0.85rem;
}

.source-card .source-page {
    color: rgba(250, 250, 250, 0.4);
    font-size: 0.75rem;
    background: rgba(108, 99, 255, 0.1);
    padding: 0.1rem 0.5rem;
    border-radius: 8px;
}

.source-card .source-text {
    color: rgba(250, 250, 250, 0.6);
    font-size: 0.82rem;
    line-height: 1.5;
    border-left: 2px solid rgba(108, 99, 255, 0.3);
    padding-left: 0.75rem;
    margin-top: 0.4rem;
    font-style: italic;
}

/* Relevance bar */
.relevance-bar {
    height: 3px;
    border-radius: 2px;
    background: linear-gradient(90deg, #6C63FF, #A78BFA);
    margin-top: 0.5rem;
    opacity: 0.6;
    transition: opacity 0.3s ease;
}

.source-card:hover .relevance-bar {
    opacity: 1;
}

/* ===== HERO / WELCOME ===== */
.hero-container {
    text-align: center;
    padding: 4rem 2rem;
    animation: fadeInUp 0.8s ease-out;
}

.hero-icon {
    font-size: 4rem;
    margin-bottom: 1rem;
    animation: pulse 3s ease-in-out infinite;
}

.hero-title {
    font-size: 1.5rem;
    font-weight: 600;
    color: #FAFAFA;
    margin-bottom: 0.5rem;
}

.hero-subtitle {
    color: rgba(250, 250, 250, 0.4);
    font-size: 0.95rem;
    line-height: 1.6;
    max-width: 500px;
    margin: 0 auto;
}

.hero-steps {
    display: flex;
    justify-content: center;
    gap: 2rem;
    margin-top: 2rem;
    flex-wrap: wrap;
}

.hero-step {
    text-align: center;
    padding: 1rem;
    max-width: 150px;
    animation: fadeInUp 0.6s ease-out;
}

.hero-step .step-icon {
    font-size: 1.8rem;
    margin-bottom: 0.5rem;
}

.hero-step .step-num {
    font-size: 0.7rem;
    color: #6C63FF;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 600;
}

.hero-step .step-text {
    font-size: 0.8rem;
    color: rgba(250, 250, 250, 0.5);
    margin-top: 0.25rem;
}

/* ===== TYPING INDICATOR ===== */
.typing-indicator {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.75rem 1rem;
    color: rgba(250, 250, 250, 0.5);
    font-size: 0.85rem;
}

.typing-dots {
    display: flex;
    gap: 4px;
}

.typing-dots span {
    width: 6px;
    height: 6px;
    background: #6C63FF;
    border-radius: 50%;
    animation: typing 1.4s infinite ease-in-out;
}

.typing-dots span:nth-child(1) { animation-delay: 0s; }
.typing-dots span:nth-child(2) { animation-delay: 0.2s; }
.typing-dots span:nth-child(3) { animation-delay: 0.4s; }

/* ===== SUCCESS TOAST ===== */
.success-toast {
    background: linear-gradient(135deg, rgba(34, 197, 94, 0.12), rgba(34, 197, 94, 0.06));
    border: 1px solid rgba(34, 197, 94, 0.25);
    border-radius: 10px;
    padding: 0.6rem 1rem;
    color: #4ADE80;
    font-size: 0.85rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
    animation: fadeInUp 0.4s ease-out;
    margin-bottom: 0.5rem;
}

/* ===== WARNING STATES ===== */
.api-warning {
    text-align: center;
    padding: 2rem;
    animation: fadeIn 0.6s ease-out;
}

.api-warning .icon {
    font-size: 2.5rem;
    margin-bottom: 0.75rem;
    animation: pulse 2s ease-in-out infinite;
}

.api-warning .text {
    color: rgba(250, 250, 250, 0.5);
    font-size: 0.9rem;
}

/* ===== MISC ===== */
/* Hide default Streamlit header/footer */
#MainMenu { visibility: hidden; }
header { visibility: hidden; }
footer { visibility: hidden; }

/* Divider */
hr {
    border-color: rgba(108, 99, 255, 0.1);
}

/* Password input styling */
input[type="password"] {
    border-radius: 8px;
    border: 1px solid rgba(108, 99, 255, 0.2);
    background: rgba(14, 17, 23, 0.6);
    transition: all 0.3s ease;
}

input[type="password"]:focus {
    border-color: rgba(108, 99, 255, 0.5);
    box-shadow: 0 0 12px rgba(108, 99, 255, 0.15);
}
</style>
""", unsafe_allow_html=True)

# --- Gradient Header ---
st.markdown("""
<div class="gradient-header">
    <h1>Chat with your PDFs</h1>
    <p>Upload documents, ask questions, get answers with citations</p>
</div>
""", unsafe_allow_html=True)

# --- Session state init ---
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

# --- Sidebar ---
with st.sidebar:
    # Brand section
    st.markdown("""
    <div class="sidebar-brand">
        <div class="logo">📄</div>
        <div class="name">PDF RAG Chat</div>
    </div>
    """, unsafe_allow_html=True)

    # API key
    st.markdown("## API Key")
    env_key = os.getenv("ANTHROPIC_API_KEY", "")
    api_key = st.text_input(
        "Anthropic API Key",
        value=env_key,
        type="password",
        help="Set ANTHROPIC_API_KEY in .env or paste here.",
        label_visibility="collapsed",
    )

    # Model toggle
    st.markdown("## Model")
    model_label = st.radio(
        "Model",
        list(MODELS.keys()),
        index=0,
        label_visibility="collapsed",
        horizontal=True,
    )
    model_id = MODELS[model_label]

    st.divider()

    # PDF upload
    doc_count = len(st.session_state.uploaded_files)
    if doc_count > 0:
        st.markdown(
            f'## Documents <span class="doc-count-badge">{doc_count}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown("## Upload PDFs")

    uploaded = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True,
        label_visibility="collapsed",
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

                # Success toast
                st.markdown(
                    f'<div class="success-toast">✅ {pdf_file.name} ready</div>',
                    unsafe_allow_html=True,
                )

    # Show uploaded files as styled chips
    if st.session_state.uploaded_files:
        for name in st.session_state.uploaded_files:
            st.markdown(
                f'<div class="doc-chip"><span class="icon">📎</span> {name}</div>',
                unsafe_allow_html=True,
            )

        st.markdown("")  # spacing
        if st.button("🗑️  Clear all", use_container_width=True):
            st.session_state.vector_store.reset()
            st.session_state.chat_history = []
            st.session_state.uploaded_files = []
            st.rerun()

# --- Main chat area ---
if not api_key:
    st.markdown("""
    <div class="api-warning">
        <div class="icon">🔑</div>
        <div class="text">Enter your Anthropic API key in the sidebar to get started</div>
    </div>
    """, unsafe_allow_html=True)

elif not st.session_state.uploaded_files:
    st.markdown("""
    <div class="hero-container">
        <div class="hero-icon">📚</div>
        <div class="hero-title">Ready to explore your documents</div>
        <div class="hero-subtitle">
            Upload PDFs in the sidebar, then ask any question.
            Get accurate answers backed by citations from your documents.
        </div>
        <div class="hero-steps">
            <div class="hero-step" style="animation-delay: 0.1s">
                <div class="step-icon">📤</div>
                <div class="step-num">Step 1</div>
                <div class="step-text">Upload your PDFs</div>
            </div>
            <div class="hero-step" style="animation-delay: 0.3s">
                <div class="step-icon">💬</div>
                <div class="step-num">Step 2</div>
                <div class="step-text">Ask a question</div>
            </div>
            <div class="hero-step" style="animation-delay: 0.5s">
                <div class="step-icon">✨</div>
                <div class="step-num">Step 3</div>
                <div class="step-text">Get cited answers</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

else:
    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📚 Sources"):
                    for src in msg["sources"]:
                        # Calculate relevance width from distance (lower = more relevant)
                        distance = src.get("distance", 0.5)
                        relevance_pct = max(10, min(100, int((1 - distance) * 100)))
                        st.markdown(f"""
                        <div class="source-card">
                            <div class="source-header">
                                <span class="source-file">📄 {src['filename']}</span>
                                <span class="source-page">Page {src['page_num']}</span>
                            </div>
                            <div class="source-text">{src['text'][:300]}{'...' if len(src['text']) > 300 else ''}</div>
                            <div class="relevance-bar" style="width: {relevance_pct}%"></div>
                        </div>
                        """, unsafe_allow_html=True)

    # Chat input
    if question := st.chat_input("Ask a question about your documents..."):
        # Show user message
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Get answer
        with st.chat_message("assistant"):
            # Typing indicator
            typing_placeholder = st.empty()
            typing_placeholder.markdown("""
            <div class="typing-indicator">
                <div class="typing-dots">
                    <span></span><span></span><span></span>
                </div>
                Thinking...
            </div>
            """, unsafe_allow_html=True)

            chunks = st.session_state.vector_store.query(question, top_k=5)
            try:
                answer = ask(
                    question=question,
                    chunks=chunks,
                    api_key=api_key,
                    model=model_id,
                )

                # Clear typing indicator and stream response
                typing_placeholder.empty()

                # Simulate streaming effect
                answer_placeholder = st.empty()
                displayed = ""
                for i, char in enumerate(answer):
                    displayed += char
                    if i % 3 == 0 or i == len(answer) - 1:
                        answer_placeholder.markdown(displayed + "▌")
                answer_placeholder.markdown(answer)

                # Show sources
                if chunks:
                    with st.expander("📚 Sources"):
                        for src in chunks:
                            distance = src.get("distance", 0.5)
                            relevance_pct = max(10, min(100, int((1 - distance) * 100)))
                            st.markdown(f"""
                            <div class="source-card">
                                <div class="source-header">
                                    <span class="source-file">📄 {src['filename']}</span>
                                    <span class="source-page">Page {src['page_num']}</span>
                                </div>
                                <div class="source-text">{src['text'][:300]}{'...' if len(src['text']) > 300 else ''}</div>
                                <div class="relevance-bar" style="width: {relevance_pct}%"></div>
                            </div>
                            """, unsafe_allow_html=True)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": chunks,
                })

            except Exception as e:
                typing_placeholder.empty()
                error_msg = f"Error: {str(e)}"
                st.error(error_msg)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": error_msg,
                })
