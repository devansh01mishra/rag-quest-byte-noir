"""Structure-aware chunking that preserves source provenance."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from document_processing.models import Chunk, SourceRecord
from document_processing.preprocessing import content_hash, normalize_text


@dataclass(frozen=True)
class ChunkingConfig:
    """Sizing rules for deterministic, citation-safe chunks."""

    target_characters: int = 850
    maximum_characters: int = 1_050
    overlap_characters: int = 125


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def _split_oversized_text(text: str, maximum_characters: int) -> list[str]:
    if len(text) <= maximum_characters:
        return [text]

    pieces: list[str] = []
    current = ""
    for sentence in _split_sentences(text):
        if current and len(current) + len(sentence) + 1 > maximum_characters:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()

    if current:
        pieces.append(current)

    if not pieces:
        return [text[index : index + maximum_characters] for index in range(0, len(text), maximum_characters)]

    split_pieces: list[str] = []
    for piece in pieces:
        if len(piece) <= maximum_characters:
            split_pieces.append(piece)
            continue
        split_pieces.extend(
            piece[index : index + maximum_characters]
            for index in range(0, len(piece), maximum_characters)
        )
    return split_pieces


def _tail_for_overlap(text: str, maximum_characters: int) -> str:
    if len(text) <= maximum_characters:
        return text
    tail = text[-maximum_characters:]
    separator = tail.find(" ")
    return tail[separator + 1 :] if separator >= 0 else tail


def _document_units(record: SourceRecord, maximum_characters: int) -> list[str]:
    paragraphs = [normalize_text(part) for part in re.split(r"\n\s*\n+", record.text)]
    units = [paragraph for paragraph in paragraphs if paragraph]
    if not units:
        units = [normalize_text(record.text)]

    return [
        piece
        for unit in units
        for piece in _split_oversized_text(unit, maximum_characters)
        if piece
    ]


def _build_chunk(record: SourceRecord, index: int, text: str) -> Chunk:
    normalized = normalize_text(text)
    metadata = dict(record.metadata)
    metadata["chunk_index"] = index
    source_identity = content_hash(record.document_id, record.citation)[:16]
    return Chunk(
        document_id=record.document_id,
        chunk_id=f"{record.document_id}:{source_identity}:chunk:{index}",
        source_type=record.source_type,
        source_name=record.source_name,
        text=normalized,
        citation=record.citation,
        content_hash=content_hash(record.document_id, record.citation, normalized),
        metadata=metadata,
    )


def chunk_record(record: SourceRecord, config: ChunkingConfig | None = None) -> list[Chunk]:
    """Split one source record without losing its citation metadata."""

    active_config = config or ChunkingConfig()
    normalized = normalize_text(record.text)
    if not normalized:
        return []

    if record.source_type in {"email", "slack", "log", "sql"}:
        pieces = _split_oversized_text(normalized, active_config.maximum_characters)
        return [_build_chunk(record, index, text) for index, text in enumerate(pieces)]

    chunks: list[Chunk] = []
    current = ""
    for unit in _document_units(record, active_config.maximum_characters):
        candidate = f"{current}\n\n{unit}".strip()
        if current and len(candidate) > active_config.maximum_characters:
            chunks.append(_build_chunk(record, len(chunks), current))
            overlap = _tail_for_overlap(current, active_config.overlap_characters)
            current = f"{overlap}\n\n{unit}".strip()
        else:
            current = candidate

        if len(current) >= active_config.target_characters:
            chunks.append(_build_chunk(record, len(chunks), current))
            current = _tail_for_overlap(current, active_config.overlap_characters)

    if current:
        if not chunks or current != chunks[-1].text:
            chunks.append(_build_chunk(record, len(chunks), current))
    return chunks


def chunk_records(
    records: Iterable[SourceRecord], config: ChunkingConfig | None = None
) -> list[Chunk]:
    """Chunk a collection of records while preserving source boundaries."""

    return [chunk for record in records for chunk in chunk_record(record, config)]
