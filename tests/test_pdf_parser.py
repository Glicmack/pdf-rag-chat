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
