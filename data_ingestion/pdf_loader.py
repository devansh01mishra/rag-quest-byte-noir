"""PDF extraction with page metadata, structure preservation, and optional OCR."""

from __future__ import annotations

import io
import re
from typing import Callable, Optional

from pypdf import PdfReader

from document_processing.models import SourceRecord
from document_processing.preprocessing import content_hash, normalize_text


def _extract_heading(page_text: str) -> Optional[str]:
    """Identify a likely heading from the opening lines of a PDF page."""
    for line in page_text.splitlines()[:5]:
        cleaned = line.strip()
        if 4 <= len(cleaned) <= 90 and not cleaned.endswith("."):
            if cleaned.isupper() or re.match(r"^(\d+(\.\d+)*|[A-Z][a-z]+)\s+", cleaned):
                return cleaned
    return None


def _default_ocr_adapter(page_bytes: bytes, page_number: int) -> str:
    """Optional OCR fallback using pytesseract when installed; returns empty string otherwise."""
    try:
        import pytesseract  # type: ignore[import-not-found]
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        return ""
    try:
        image = Image.open(io.BytesIO(page_bytes))
        return pytesseract.image_to_string(image) or ""
    except Exception:
        return ""


def load_pdf_bytes(
    filename: str,
    content: bytes,
    *,
    ocr_adapter: Optional[Callable[[bytes, int], str]] = None,
    source_id: Optional[str] = None,
) -> list[SourceRecord]:
    """Extract page-level SourceRecords from PDF bytes preserving metadata and citations."""
    reader = PdfReader(io.BytesIO(content))
    doc_meta = {}
    if reader.metadata:
        for key in ("/Title", "/Author", "/Subject", "/Creator"):
            val = reader.metadata.get(key)
            if val:
                doc_meta[key.lstrip("/").lower()] = str(val)

    doc_id = source_id or content_hash("pdf", filename)[:24]
    total_pages = len(reader.pages)
    records: list[SourceRecord] = []
    ocr_fn = ocr_adapter or _default_ocr_adapter

    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        used_ocr = False
        if not raw_text.strip() and ocr_fn is not None:
            # Attempt OCR on embedded page images if text layer is absent.
            images = getattr(page, "images", None) or []
            ocr_parts: list[str] = []
            for img in images:
                img_data = getattr(img, "data", None)
                if img_data:
                    ocr_text = ocr_fn(img_data, page_number)
                    if ocr_text and ocr_text.strip():
                        ocr_parts.append(ocr_text.strip())
            if ocr_parts:
                raw_text = "\n".join(ocr_parts)
                used_ocr = True

        normalized = normalize_text(raw_text)
        if not normalized:
            continue

        heading = _extract_heading(normalized)
        records.append(
            SourceRecord(
                document_id=doc_id,
                source_type="document",
                source_name=filename,
                text=normalized,
                citation=f"[PDF: {filename} | page={page_number}]",
                metadata={
                    "filename": filename,
                    "file_type": "pdf",
                    "page": page_number,
                    "page_number": page_number,
                    "total_pages": total_pages,
                    "section": heading or f"page-{page_number}",
                    "heading": heading,
                    "ocr_used": used_ocr,
                    "pdf_metadata": doc_meta,
                    "record_identity": f"page:{page_number}",
                },
            )
        )

    return records
