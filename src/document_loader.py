"""Read supported files into pages, then split them into chunks with exact locations."""
import hashlib
from dataclasses import dataclass
from pathlib import Path

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_UPLOAD_MB,
    MIN_PDF_TEXT_CHARS,
    SUPPORTED_EXTENSIONS,
)
from src.text_splitter import line_number_at, split_text


class DocumentError(Exception):
    """A problem with a file that the user can fix. The message is shown in the app."""


@dataclass(frozen=True)
class Page:
    kind: str            # "pdf", "docx" or "text"
    number: int | None   # PDF page number; None for other types
    text: str


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str          # original file name, e.g. "Product_Specs.pdf"
    location: str        # e.g. "page 3", "lines 40-52", "section 2"
    page: int | None = None
    start_line: int | None = None
    end_line: int | None = None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_type_label(name: str) -> str:
    return SUPPORTED_EXTENSIONS.get(Path(name).suffix.lower(), "File")


def check_upload(name: str, size_bytes: int) -> None:
    """Raise DocumentError if an uploaded file cannot be accepted."""
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentError(f"'{name}' is not a supported file type. Supported types: {supported}.")
    if size_bytes == 0:
        raise DocumentError(f"'{name}' is empty.")
    if size_bytes > MAX_UPLOAD_MB * 1024 * 1024:
        raise DocumentError(f"'{name}' is larger than the {MAX_UPLOAD_MB} MB limit.")


def read_pages(path: Path) -> list[Page]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _read_pdf(path)
    if ext == ".docx":
        return _read_docx(path)
    if ext in SUPPORTED_EXTENSIONS:
        return _read_text(path)
    raise DocumentError(f"'{path.name}' is not a supported file type.")


def _read_pdf(path: Path) -> list[Page]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentError("pypdf is not installed. Run: pip install -r requirements.txt") from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentError(f"'{path.name}' could not be opened. The PDF may be corrupted.") from exc

    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
        except Exception:
            unlocked = None
        if not unlocked:
            raise DocumentError(
                f"'{path.name}' is password-protected. Remove the password, then upload it again."
            )

    if len(reader.pages) == 0:
        raise DocumentError(f"'{path.name}' has no pages.")

    pages: list[Page] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append(Page("pdf", number, text))

    total_chars = sum(len(p.text.strip()) for p in pages)
    if total_chars < MIN_PDF_TEXT_CHARS:
        raise DocumentError(
            f"'{path.name}' has almost no selectable text. It is probably a scanned PDF. "
            "Scanned PDFs need OCR (for example OCRmyPDF) before they can be indexed."
        )
    return pages


def _read_docx(path: Path) -> list[Page]:
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:
        raise DocumentError("python-docx is not installed. Run: pip install -r requirements.txt") from exc

    try:
        doc = Document(str(path))
    except Exception as exc:
        raise DocumentError(
            f"'{path.name}' could not be opened. The Word file may be corrupted or password-protected."
        ) from exc

    # Walk the body in order so paragraphs and tables keep their original sequence
    lines: list[str] = []
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            lines.append(Paragraph(child, doc).text)
        elif tag == "tbl":
            for row in Table(child, doc).rows:
                lines.append(" | ".join(cell.text.strip() for cell in row.cells))

    text = "\n".join(lines)
    if not text.strip():
        raise DocumentError(f"'{path.name}' contains no text.")
    return [Page("docx", None, text)]


def _read_text(path: Path) -> list[Page]:
    raw = path.read_bytes()
    if b"\x00" in raw[:8192]:
        raise DocumentError(f"'{path.name}' looks like a binary file, not a text file.")
    text = raw.decode("utf-8-sig", errors="replace")
    if not text.strip():
        raise DocumentError(f"'{path.name}' is empty.")
    return [Page("text", None, text)]


def build_chunks(pages: list[Page], source: str) -> list[Chunk]:
    """Chunk each page separately so every chunk maps to exactly one location."""
    chunks: list[Chunk] = []
    docx_section = 0
    for page in pages:
        for span in split_text(page.text, CHUNK_SIZE, CHUNK_OVERLAP):
            if page.kind == "pdf":
                chunks.append(Chunk(span.text, source, f"page {page.number}", page=page.number))
            elif page.kind == "docx":
                docx_section += 1
                chunks.append(Chunk(span.text, source, f"section {docx_section}"))
            else:
                start = line_number_at(page.text, span.start)
                end = line_number_at(page.text, span.end - 1)
                location = f"line {start}" if start == end else f"lines {start}-{end}"
                chunks.append(Chunk(span.text, source, location, start_line=start, end_line=end))
    return chunks


def load_document_chunks(path: Path, source: str | None = None) -> list[Chunk]:
    """Read a file from disk and return its chunks. Raises DocumentError on failure."""
    pages = read_pages(path)
    chunks = build_chunks(pages, source or path.name)
    if not chunks:
        raise DocumentError(f"'{path.name}' has no text that can be indexed.")
    return chunks


def pdf_page_count(path: Path) -> int | None:
    """Return the number of PDF pages without extracting text, or None for other types."""
    if path.suffix.lower() != ".pdf":
        return None
    try:
        from pypdf import PdfReader
        return len(PdfReader(str(path)).pages)
    except Exception:
        return None
