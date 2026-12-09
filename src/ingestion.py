"""PDF, TXT and DOCX ingestion with page/source provenance."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
from pathlib import Path
import re
from typing import Any, Iterable

from .cache import MemoryCache
from .config import SETTINGS

_INGESTION_CACHE = MemoryCache(max_items=64, ttl_seconds=SETTINGS.cache_ttl_seconds)


class DocumentIngestionError(ValueError):
    """Raised when a document cannot be converted into usable text."""


def _import_pymupdf():
    try:
        import pymupdf as fitz
        return fitz
    except ImportError:
        import fitz
        return fitz


def _fast_bytes_fingerprint(payload: bytes | bytearray | memoryview) -> str:
    """Compute a fast content fingerprint without scanning 500MB+ linearly."""
    size = len(payload)
    h = hashlib.sha256()
    h.update(size.to_bytes(8, "little"))
    if size <= 262144:
        h.update(payload)
    else:
        h.update(memoryview(payload)[:65536])
        mid = size // 2
        h.update(memoryview(payload)[mid - 32768:mid + 32768])
        h.update(memoryview(payload)[-65536:])
    return h.hexdigest()


def clean_text(text: str) -> str:
    text = (text or "").replace("\x00", " ").replace("\ufeff", " ")
    text = re.sub(r"-\s*\n\s*", "", text)  # repair hyphenated line wraps
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t\f\v ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_input(document: Any) -> tuple[str, bytes | bytearray | memoryview | None, str | None, Path | None, int | None]:
    if isinstance(document, (bytes, bytearray)):
        return "uploaded_document", document, None, None, len(document)
    if hasattr(document, "read"):
        name = getattr(document, "name", None)
        suffix = Path(str(name or "")).suffix.lower() or None
        source = Path(str(name or "uploaded_document")).name
        try:
            if hasattr(document, "getvalue"):
                payload = document.getvalue()
                if isinstance(payload, str):
                    payload = payload.encode("utf-8")
                return source, payload, suffix, None, len(payload)
            if hasattr(document, "getbuffer"):
                buf = document.getbuffer()
                return source, buf, suffix, None, len(buf)
            if hasattr(document, "seek"):
                document.seek(0)
            payload = document.read()
            if hasattr(document, "seek"):
                document.seek(0)
        except Exception as exc:
            raise DocumentIngestionError(f"Could not read uploaded document: {exc}") from exc
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        return source, payload, suffix, None, len(payload)
    path = Path(str(document)).expanduser()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")
    try:
        size = path.stat().st_size
        return path.name, None, path.suffix.lower(), path, size
    except OSError as exc:
        raise DocumentIngestionError(f"Could not read {path.name}: {exc}") from exc


def load_document(document: Any) -> dict:
    """Load a PDF, TXT or DOCX path/upload into normalized text sections.

    Returns: {source, file_type, sections, warnings}. Page numbers are 1-based
    for PDF and None for formats without reliable page-layout information.
    """
    source, payload, suffix, file_path, size_bytes = _read_input(document)
    if payload is None and file_path is None:
        raise DocumentIngestionError("No document content was supplied")

    # File size validation before reading large files into memory (Task 5)
    actual_size = size_bytes if size_bytes is not None else len(payload)
    if actual_size > SETTINGS.max_upload_size_bytes:
        limit_mb = SETTINGS.max_upload_size_bytes / (1024 * 1024)
        actual_mb = actual_size / (1024 * 1024)
        raise DocumentIngestionError(
            f"Document '{source}' ({actual_mb:.1f} MB) exceeds maximum allowed file size of {limit_mb:.0f} MB."
        )

    if suffix is None:
        suffix = Path(source).suffix.lower()
    if not suffix:
        # Try UTF-8 text as a safe default for byte uploads without a filename.
        suffix = ".txt"

    # Supported file type validation (Task 5)
    if suffix not in SETTINGS.supported_file_extensions:
        raise DocumentIngestionError(
            f"Unsupported file type '{suffix or 'unknown'}'. Supported formats are: {', '.join(SETTINGS.supported_file_extensions)}."
        )

    if file_path is not None:
        stat = file_path.stat()
        cache_key = f"path:{file_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{SETTINGS.max_upload_size_bytes}:{SETTINGS.max_pdf_pages}"
    else:
        fp = _fast_bytes_fingerprint(payload)
        cache_key = f"mem:{source}:{actual_size}:{fp}:{SETTINGS.max_upload_size_bytes}:{SETTINGS.max_pdf_pages}"

    cached = _INGESTION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    warnings: list[str] = []
    sections: list[dict] = []

    if suffix == ".pdf":
        try:
            fitz = _import_pymupdf()
            pdf_ctx = fitz.open(file_path) if file_path is not None else fitz.open(stream=payload, filetype="pdf")
            with pdf_ctx as pdf:
                # PDF page count limit validation (Task 5)
                if len(pdf) > SETTINGS.max_pdf_pages:
                    raise DocumentIngestionError(
                        f"PDF '{source}' contains {len(pdf)} pages, which exceeds the maximum allowed limit of {SETTINGS.max_pdf_pages} pages."
                    )
                if pdf.is_encrypted:
                    raise DocumentIngestionError("The PDF is password-protected; provide an unlocked copy.")
                empty_pages = []
                for page_index, page in enumerate(pdf, start=1):
                    text = clean_text(page.get_text("text"))
                    if not text:
                        empty_pages.append(page_index)
                        continue
                    sections.append({"page": page_index, "paragraph": None, "source": source, "text": text})
                if empty_pages:
                    warnings.append(f"Skipped {len(empty_pages)} page(s) with no extractable text: {empty_pages}.")
        except DocumentIngestionError:
            raise
        except Exception as exc:
            raise DocumentIngestionError(f"Could not parse PDF '{source}': {exc}") from exc
        if not sections:
            raise DocumentIngestionError(
                f"'{source}' contains no extractable text. It may be a scanned/image-only PDF. "
                "OCR is not enabled in this prototype; provide a text-based PDF or TXT/DOCX file."
            )
        file_type = "pdf"

    elif suffix == ".txt":
        if payload is None and file_path is not None:
            try:
                payload = file_path.read_bytes()
            except OSError as exc:
                raise DocumentIngestionError(f"Could not read {source}: {exc}") from exc
        raw_bytes = bytes(payload) if isinstance(payload, memoryview) else payload
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw_bytes.decode("utf-8", errors="replace")
            warnings.append("Some invalid UTF-8 bytes were replaced during text decoding.")
        text = clean_text(text)
        if text:
            # Preserve paragraph boundaries for retrieval and citations.
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            if not paragraphs:
                paragraphs = [text]
            sections = [
                {"page": None, "paragraph": idx + 1, "source": source, "text": paragraph}
                for idx, paragraph in enumerate(paragraphs)
            ]
        if not sections:
            raise DocumentIngestionError(f"'{source}' is empty after text cleaning.")
        file_type = "txt"

    elif suffix == ".docx":
        docx_err = None
        try:
            from docx import Document
            doc_stream = str(file_path) if file_path is not None else BytesIO(payload)
            doc = Document(doc_stream)
            paragraph_no = 0
            for paragraph in doc.paragraphs:
                text = clean_text(paragraph.text)
                if text:
                    paragraph_no += 1
                    sections.append({"page": None, "paragraph": paragraph_no, "source": source, "text": text})
            # Include table contents, which frequently contain policy values.
            for table in doc.tables:
                for row in table.rows:
                    cells = [clean_text(cell.text) for cell in row.cells]
                    row_text = " | ".join(cell for cell in cells if cell)
                    if row_text:
                        paragraph_no += 1
                        sections.append({"page": None, "paragraph": paragraph_no, "source": source, "text": row_text})
        except Exception as exc:
            docx_err = exc

        # Fallback: extract <w:t> text from OOXML word/*.xml (handles strict-OOXML, textboxes, headers)
        if not sections:
            try:
                import zipfile
                import xml.etree.ElementTree as ET
                zf_src = str(file_path) if file_path is not None else BytesIO(payload)
                with zipfile.ZipFile(zf_src) as zf:
                    xml_names = [
                        n for n in sorted(zf.namelist())
                        if n.startswith("word/") and n.endswith(".xml")
                        and any(k in n for k in ("document", "header", "footer"))
                    ]
                    paragraph_no = 0
                    for xml_name in xml_names:
                        root = ET.fromstring(zf.read(xml_name))
                        for p_elem in root.iter():
                            if p_elem.tag.endswith("}p") or p_elem.tag == "p":
                                texts = [
                                    t.text for t in p_elem.iter()
                                    if (t.tag.endswith("}t") or t.tag == "t") and t.text
                                ]
                                text = clean_text("".join(texts))
                                if text:
                                    paragraph_no += 1
                                    sections.append({"page": None, "paragraph": paragraph_no, "source": source, "text": text})
            except Exception as xml_exc:
                if docx_err is not None:
                    raise DocumentIngestionError(f"Could not parse DOCX '{source}': {docx_err}") from docx_err
                raise DocumentIngestionError(f"Could not parse DOCX '{source}': {xml_exc}") from xml_exc

        if not sections:
            if docx_err is not None:
                raise DocumentIngestionError(f"Could not parse DOCX '{source}': {docx_err}") from docx_err
            raise DocumentIngestionError(f"'{source}' contains no readable paragraphs or table text.")
        warnings.append("DOCX page numbers are unavailable from the document structure; paragraph references are used instead.")
        file_type = "docx"

    else:
        raise DocumentIngestionError(
            f"Unsupported file type '{suffix or 'unknown'}'. Supported formats are PDF, TXT and DOCX."
        )

    result = {
        "source": source,
        "file_type": file_type,
        "sections": sections,
        "warnings": warnings,
        "text": "\n\n".join(section["text"] for section in sections),
    }
    _INGESTION_CACHE.set(cache_key, result)
    return result


def _load_document_safe(document: Any) -> dict:
    try:
        return load_document(document)
    except Exception as exc:
        name = getattr(document, "name", None) or str(document)
        return {"_skipped": True, "source": Path(str(name)).name, "error": str(exc)}


def load_documents(documents: Iterable[Any], max_workers: int = 4, skip_errors: bool = False) -> list[dict]:
    """Ingest multiple documents concurrently while preserving input order."""
    docs = list(documents or [])
    if not docs:
        return []
    loader = _load_document_safe if skip_errors else load_document
    if len(docs) == 1:
        return [loader(docs[0])]
    workers = min(max(1, int(max_workers)), len(docs))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(loader, docs))


# Backwards-compatible alias used in earlier drafts.
ingest = load_document
