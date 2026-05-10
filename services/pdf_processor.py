from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

from utils.text import clean_text


class PDFProcessingError(RuntimeError):
    pass


class PDFProcessor:
    def __init__(self, max_mb: int = 50) -> None:
        self.max_bytes = max_mb * 1024 * 1024

    def validate(self, uploaded_file: BinaryIO, filename: str) -> bytes:
        data = uploaded_file.read()
        uploaded_file.seek(0)

        if not filename.lower().endswith(".pdf"):
            raise PDFProcessingError("Please upload a valid PDF file.")
        if not data.startswith(b"%PDF"):
            raise PDFProcessingError("The uploaded file does not appear to be a PDF.")
        if len(data) > self.max_bytes:
            raise PDFProcessingError(f"PDF is too large. Limit is {self.max_bytes // (1024 * 1024)} MB.")
        return data

    def extract_text(self, pdf_bytes: bytes, max_pages: int | None = 8) -> tuple[str, int]:
        with NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_bytes)
            tmp_path = Path(tmp.name)

        try:
            text, pages = self._extract_with_pymupdf(tmp_path, max_pages=max_pages)
            if len(text.strip()) < 200:
                text, pages = self._extract_with_pdfplumber(tmp_path, max_pages=max_pages)
        finally:
            tmp_path.unlink(missing_ok=True)

        text = clean_text(text)
        if not text:
            raise PDFProcessingError("No extractable text was found. Scanned PDFs need OCR before verification.")
        return text, pages

    def _extract_with_pymupdf(self, path: Path, max_pages: int | None = 8) -> tuple[str, int]:
        try:
            import fitz

            doc = fitz.open(path)
            pages = doc.page_count if max_pages is None else min(doc.page_count, max_pages)
            text_parts = []
            for page_index in range(pages):
                page = doc.load_page(page_index)
                text_parts.append(f"\n\n[Page {page_index + 1}]\n{page.get_text('text')}")
            doc.close()
            return "\n".join(text_parts), pages
        except Exception as exc:
            raise PDFProcessingError(f"PyMuPDF failed to read the PDF: {exc}") from exc

    def _extract_with_pdfplumber(self, path: Path, max_pages: int | None = 8) -> tuple[str, int]:
        try:
            import pdfplumber

            text_parts = []
            with pdfplumber.open(path) as pdf:
                pages = pdf.pages if max_pages is None else pdf.pages[:max_pages]
                for idx, page in enumerate(pages):
                    text_parts.append(f"\n\n[Page {idx + 1}]\n{page.extract_text() or ''}")
                return "\n".join(text_parts), len(pages)
        except Exception as exc:
            raise PDFProcessingError(f"pdfplumber failed to read the PDF: {exc}") from exc
