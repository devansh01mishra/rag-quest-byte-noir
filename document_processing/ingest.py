"""One-time dataset ingestion entry point for the local development index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from document_processing.chunking import chunk_records
from document_processing.extraction import extract_dataset
from retrieval_engine.retriever import index_chunks
from retrieval_engine.vector_store import LocalVectorStore


def ingest_dataset(dataset_root: str | Path, **index_options: Any) -> dict[str, int]:
    """Extract, chunk, embed, and index all supported dataset sources."""

    records, chunks = prepare_dataset(dataset_root)
    indexed_count = index_chunks(chunks, **index_options)
    return {"records": len(records), "chunks": len(chunks), "indexed": indexed_count}


def prepare_dataset(dataset_root: str | Path) -> tuple[list[Any], list[Any]]:
    """Extract and chunk a dataset without calling an embedding provider."""

    records = extract_dataset(dataset_root)
    return records, chunk_records(records)


def main() -> None:
    """Run dataset preparation or full local-index ingestion from the command line."""

    parser = argparse.ArgumentParser(description="Prepare or index an evidence dataset.")
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reset-index", action="store_true")
    arguments = parser.parse_args()

    if arguments.reset_index:
        LocalVectorStore().clear()
    records, chunks = prepare_dataset(arguments.dataset_root)
    report: dict[str, int] = {"records": len(records), "chunks": len(chunks)}
    if not arguments.dry_run:
        def report_progress(indexed: int, total: int) -> None:
            print(f"Indexed {indexed}/{total} chunks", flush=True)

        report["indexed"] = index_chunks(chunks, progress_callback=report_progress)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
