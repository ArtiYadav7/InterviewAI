import logging
from pathlib import Path, PureWindowsPath
from typing import BinaryIO, Iterable
from zipfile import ZipFile

import pdfplumber
from docx import Document
from docx.table import _Cell
from docx.text.paragraph import Paragraph
from pdfminer.pdfdocument import PDFEncryptionError
from pdfplumber.utils.exceptions import PdfminerException


MAX_TEXT_CHARS = 50_000
MIN_TEXT_ALNUM = 10
MAX_PDF_PAGES = 50
MAX_DOCX_EXPANDED_BYTES = 30 * 1024 * 1024
MAX_DOCX_ENTRIES = 1000

# Parser diagnostics can include values from a private document.
for package in ("pdfminer", "pdfplumber"):
    logging.getLogger(package).setLevel(logging.CRITICAL + 1)


class DocumentError(ValueError):
    """A safe error message for a document the application cannot process."""

    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


def document_extension(filename: str) -> str:
    extension = PureWindowsPath(filename).suffix.lower()
    if extension not in {".pdf", ".docx"}:
        raise DocumentError("Upload a PDF or DOCX resume.", status_code=415)
    return extension


def collect_text(parts: Iterable[str], separator: str) -> str:
    collected = []
    length = 0
    for part in parts:
        part = part.strip()
        length += len(part) + (len(separator) if collected else 0)
        if length > MAX_TEXT_CHARS:
            raise DocumentError(
                f"Resume text exceeds the {MAX_TEXT_CHARS:,}-character limit.", status_code=413
            )
        collected.append(part)
    return separator.join(collected).strip()


def pdf_text(source: BinaryIO) -> str:
    header = source.read(1024)
    source.seek(0)
    if b"%PDF-" not in header:
        raise DocumentError("The file is not a readable PDF.")

    try:
        with pdfplumber.open(source) as pdf:
            if not pdf.doc.is_extractable:
                raise DocumentError("Unlock the PDF and allow text extraction before uploading.")
            if len(pdf.pages) > MAX_PDF_PAGES:
                raise DocumentError(
                    f"The PDF exceeds the {MAX_PDF_PAGES}-page limit.", status_code=413
                )
            return collect_text(pdf_pages_text(pdf.pages), "\n\n")
    except PdfminerException as exc:
        if exc.args and isinstance(exc.args[0], PDFEncryptionError):
            raise DocumentError("Unlock the password-protected PDF before uploading.") from None
        raise


def pdf_pages_text(pages) -> Iterable[str]:
    for page in pages:
        try:
            yield page.extract_text() or ""
        finally:
            page.close()


def docx_blocks(container) -> Iterable[str]:
    for block in container.iter_inner_content():
        if isinstance(block, Paragraph):
            if block.text.strip():
                yield block.text
        else:
            for row in block.rows:
                # Read physical cells once, without expanding Word's merged-cell grid.
                for cell in row._tr.tc_lst:
                    yield from docx_blocks(_Cell(cell, block))


def docx_text(source: BinaryIO) -> str:
    header = source.read(8)
    source.seek(0)
    if header == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise DocumentError("Upload an unlocked DOCX. Encrypted Word files and legacy DOC files are unsupported.")
    if not header.startswith(b"PK\x03\x04"):
        raise DocumentError("The file is not a readable DOCX.")

    with ZipFile(source) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_DOCX_ENTRIES or sum(item.file_size for item in entries) > MAX_DOCX_EXPANDED_BYTES:
            raise DocumentError("The expanded DOCX exceeds the document processing limit.", status_code=413)
        if any(item.flag_bits & 1 for item in entries):
            raise DocumentError("Unlock the password-protected DOCX before uploading.")

    source.seek(0)
    return collect_text(docx_blocks(Document(source)), "\n")


def extract_text(source: BinaryIO | str | Path, filename: str | None = None) -> str:
    if isinstance(source, (str, Path)):
        path = Path(source)
        extension = document_extension(path.name)
        try:
            with path.open("rb") as stream:
                return extract_text(stream, path.name)
        except OSError:
            raise DocumentError(f"The {extension[1:].upper()} could not be opened.") from None

    extension = document_extension(filename or "")
    try:
        source.seek(0)
        text = pdf_text(source) if extension == ".pdf" else docx_text(source)
    except DocumentError:
        raise
    except Exception:
        # Third-party parser exceptions can contain private document text.
        raise DocumentError(f"The {extension[1:].upper()} could not be read. Upload a valid, unlocked file.") from None

    if sum(char.isalnum() for char in text) < MIN_TEXT_ALNUM:
        if extension == ".pdf":
            raise DocumentError("The PDF has insufficient readable text. For scanned or image-only resumes, upload a text-based PDF or DOCX.")
        raise DocumentError("The DOCX has insufficient readable text to analyze.")
    return text
