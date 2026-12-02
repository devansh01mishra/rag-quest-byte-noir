"""Loaders for DOCX, TXT, Markdown, HTML, and safe XML documents."""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from typing import Any, Optional

from docx import Document as DocxDocument

from document_processing.models import SourceRecord
from document_processing.preprocessing import content_hash, normalize_text


class _SafeHTMLTextExtractor(HTMLParser):
    """Extract readable headings and paragraphs from HTML while skipping scripts/styles."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._blocks: list[str] = []
        self._current: list[str] = []
        self.title: str = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        tag_lower = tag.lower()
        if tag_lower in {"script", "style", "noscript"}:
            self._skip_depth += 1
        elif tag_lower == "title":
            self._in_title = True
        elif tag_lower in {"p", "div", "section", "li", "tr", "h1", "h2", "h3", "h4", "br"}:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag_lower == "title":
            self._in_title = False
        elif tag_lower in {"p", "div", "section", "li", "tr", "h1", "h2", "h3", "h4"}:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title = (self.title + " " + data).strip()
            return
        if data.strip():
            self._current.append(data.strip())

    def _flush(self) -> None:
        if self._current:
            self._blocks.append(" ".join(self._current))
            self._current = []

    def get_text(self) -> str:
        self._flush()
        return "\n\n".join(self._blocks)


def load_docx_bytes(
    filename: str,
    content: bytes,
    *,
    source_id: Optional[str] = None,
) -> list[SourceRecord]:
    """Extract headings, paragraphs, tables, and core properties from DOCX bytes."""
    doc = DocxDocument(io.BytesIO(content))
    doc_id = source_id or content_hash("docx", filename)[:24]

    core = doc.core_properties
    doc_meta: dict[str, Any] = {}
    if getattr(core, "title", None):
        doc_meta["title"] = str(core.title)
    if getattr(core, "author", None):
        doc_meta["author"] = str(core.author)

    sections: list[tuple[str, list[str]]] = []
    current_heading = "root"
    current_paragraphs: list[str] = []

    for paragraph in doc.paragraphs:
        value = normalize_text(paragraph.text)
        if not value:
            continue
        style_name = getattr(paragraph.style, "name", "") or ""
        if style_name.lower().startswith("heading"):
            if current_paragraphs:
                sections.append((current_heading, current_paragraphs))
            current_heading = value
            current_paragraphs = []
        else:
            current_paragraphs.append(value)

    if current_paragraphs:
        sections.append((current_heading, current_paragraphs))

    records: list[SourceRecord] = []
    for idx, (section_name, paragraphs) in enumerate(sections, start=1):
        text = normalize_text("\n\n".join(paragraphs))
        if not text:
            continue
        records.append(
            SourceRecord(
                document_id=doc_id,
                source_type="document",
                source_name=filename,
                text=text,
                citation=f"[DOC: {filename}#section:{section_name}]",
                metadata={
                    "filename": filename,
                    "file_type": "docx",
                    "section": section_name,
                    "doc_metadata": doc_meta,
                    "record_identity": f"section:{idx}:{section_name}",
                },
            )
        )

    # Extract tables preserving header-to-cell associations.
    for table_idx, table in enumerate(doc.tables, start=1):
        rows = [
            [normalize_text(cell.text) for cell in row.cells]
            for row in table.rows
        ]
        rows = [r for r in rows if any(r)]
        if not rows:
            continue
        headers = rows[0]
        data_rows = rows[1:] if len(rows) > 1 else [rows[0]]
        lines: list[str] = []
        for r_idx, row_vals in enumerate(data_rows, start=1):
            if len(headers) == len(row_vals) and len(rows) > 1:
                paired = "; ".join(f"{h or f'col_{i+1}'}: {v}" for i, (h, v) in enumerate(zip(headers, row_vals)) if v)
            else:
                paired = "; ".join(v for v in row_vals if v)
            if paired:
                lines.append(f"Row {r_idx}: {paired}")
        if lines:
            records.append(
                SourceRecord(
                    document_id=doc_id,
                    source_type="document",
                    source_name=filename,
                    text="\n".join(lines),
                    citation=f"[DOC: {filename}#table:{table_idx}]",
                    metadata={
                        "filename": filename,
                        "file_type": "docx",
                        "section": f"table-{table_idx}",
                        "table_index": table_idx,
                        "record_identity": f"table:{table_idx}",
                    },
                )
            )

    return records


def load_text_or_markdown_bytes(
    filename: str,
    content: bytes,
    *,
    file_type: str = "txt",
    source_id: Optional[str] = None,
) -> list[SourceRecord]:
    """Extract sections from plain text or Markdown bytes."""
    text = content.decode("utf-8", errors="replace")
    doc_id = source_id or content_hash(file_type, filename)[:24]

    if file_type == "md":
        sections: list[tuple[str, list[str]]] = []
        heading = "root"
        buf: list[str] = []
        for line in text.splitlines():
            match = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
            if match:
                if buf:
                    sections.append((heading, buf))
                heading = match.group(2).strip()
                buf = []
            else:
                buf.append(line)
        if buf:
            sections.append((heading, buf))

        records: list[SourceRecord] = []
        for idx, (sec, lines) in enumerate(sections, start=1):
            norm = normalize_text("\n".join(lines))
            if not norm:
                continue
            records.append(
                SourceRecord(
                    document_id=doc_id,
                    source_type="document",
                    source_name=filename,
                    text=norm,
                    citation=f"[DOC: {filename}#section:{sec}]",
                    metadata={
                        "filename": filename,
                        "file_type": file_type,
                        "section": sec,
                        "record_identity": f"section:{idx}:{sec}",
                    },
                )
            )
        if records:
            return records

    normalized = normalize_text(text)
    if not normalized:
        return []
    return [
        SourceRecord(
            document_id=doc_id,
            source_type="document",
            source_name=filename,
            text=normalized,
            citation=f"[DOC: {filename}#section:root]",
            metadata={
                "filename": filename,
                "file_type": file_type,
                "section": "root",
                "record_identity": "root",
            },
        )
    ]


def load_html_bytes(
    filename: str,
    content: bytes,
    *,
    source_id: Optional[str] = None,
) -> list[SourceRecord]:
    """Extract clean readable text and title from HTML bytes."""
    raw = content.decode("utf-8", errors="replace")
    parser = _SafeHTMLTextExtractor()
    parser.feed(raw)
    parser.close()
    text = normalize_text(parser.get_text())
    if not text:
        return []
    doc_id = source_id or content_hash("html", filename)[:24]
    return [
        SourceRecord(
            document_id=doc_id,
            source_type="document",
            source_name=filename,
            text=text,
            citation=f"[DOC: {filename}#section:html]",
            metadata={
                "filename": filename,
                "file_type": "html",
                "title": parser.title or filename,
                "section": parser.title or "html",
                "record_identity": "html",
            },
        )
    ]


def load_xml_bytes(
    filename: str,
    content: bytes,
    *,
    source_id: Optional[str] = None,
) -> list[SourceRecord]:
    """Safely parse XML (blocking DOCTYPE/ENTITY declarations) into structured SourceRecords."""
    raw = content.decode("utf-8", errors="replace")
    if re.search(r"<!(DOCTYPE|ENTITY)\b", raw, re.IGNORECASE):
        raise ValueError(f"XML file '{filename}' contains disallowed DOCTYPE/ENTITY declarations.")

    root = ET.fromstring(raw)
    doc_id = source_id or content_hash("xml", filename)[:24]
    lines: list[str] = []

    def _walk(elem: ET.Element, path: str) -> None:
        tag = elem.tag.split("}", 1)[-1]
        cur_path = f"{path}/{tag}" if path else tag
        attrs = " ".join(f"{k}={v}" for k, v in elem.attrib.items())
        text = normalize_text(elem.text or "")
        if text or attrs:
            detail = f"{cur_path}"
            if attrs:
                detail += f" ({attrs})"
            if text:
                detail += f": {text}"
            lines.append(detail)
        for child in elem:
            _walk(child, cur_path)

    _walk(root, "")
    joined = normalize_text("\n".join(lines))
    if not joined:
        return []
    return [
        SourceRecord(
            document_id=doc_id,
            source_type="document",
            source_name=filename,
            text=joined,
            citation=f"[DOC: {filename}#xml:{root.tag.split('}', 1)[-1]}]",
            metadata={
                "filename": filename,
                "file_type": "xml",
                "section": root.tag.split("}", 1)[-1],
                "record_identity": "xml",
            },
        )
    ]
