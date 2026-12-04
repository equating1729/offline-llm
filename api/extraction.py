"""Text extraction and cleaning for uploaded documents.

Every extractor returns ``[(page_number | None, text), ...]``. Only PDFs have
real pages; the other formats come back as a single ``(None, text)`` entry.
"""

from __future__ import annotations

import re
from pathlib import Path

PageText = tuple[int | None, str]


class ExtractionError(Exception):
    """The file could not be read or contains no extractable text."""


_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t\u00a0]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalise extracted text without destroying paragraph structure."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # "docu-\nment" -> "document"
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


def _read_text_file(path: Path) -> list[PageText]:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            return [(None, raw.decode(encoding))]
        except UnicodeError:
            continue
    return [(None, raw.decode("latin-1", errors="replace"))]


def _read_pdf(path: Path) -> list[PageText]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001 - library raises several types
                raise ExtractionError("The PDF is password-protected.") from exc
        return [
            (number, page.extract_text() or "")
            for number, page in enumerate(reader.pages, start=1)
        ]
    except PyPdfError as exc:
        raise ExtractionError(f"Could not read the PDF: {exc}") from exc


def _read_docx(path: Path) -> list[PageText]:
    from docx import Document as DocxDocument
    from docx.opc.exceptions import PackageNotFoundError

    try:
        document = DocxDocument(str(path))
    except (PackageNotFoundError, KeyError, ValueError) as exc:
        raise ExtractionError("Could not read the DOCX file.") from exc

    blocks = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))
    return [(None, "\n\n".join(blocks))]


_READERS = {
    ".txt": _read_text_file,
    ".md": _read_text_file,
    ".pdf": _read_pdf,
    ".docx": _read_docx,
}


def extract_pages(path: Path, ext: str) -> list[PageText]:
    """Read ``path`` and return cleaned, non-empty ``(page, text)`` pairs."""
    reader = _READERS.get(ext.lower())
    if reader is None:
        raise ExtractionError(f"Unsupported file type: {ext}")

    pages = [(number, clean_text(text)) for number, text in reader(path)]
    pages = [(number, text) for number, text in pages if text]

    if not pages:
        raise ExtractionError(
            "No extractable text found. Scanned PDFs need OCR, which is not supported."
        )
    return pages
