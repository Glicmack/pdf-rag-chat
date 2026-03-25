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
