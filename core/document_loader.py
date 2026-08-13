"""Loads raw text out of PDF files."""
from pathlib import Path
from pypdf import PdfReader


class DocumentLoader:
    """Extracts plain text from a PDF file, page by page."""

    def load(self, file_path: Path) -> str:
        reader = PdfReader(str(file_path))
        pages_text = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)
        return "\n".join(pages_text)
