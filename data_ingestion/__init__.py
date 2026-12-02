"""Universal data ingestion engine for Hyper-RAG 2.0."""

from data_ingestion.extraction_manager import ExtractionBundle, extract_file_bundle
from data_ingestion.file_detector import (
    SUPPORTED_EXTENSIONS,
    DetectedFile,
    UnsupportedFileError,
    detect_file,
)

__all__ = [
    "DetectedFile",
    "ExtractionBundle",
    "SUPPORTED_EXTENSIONS",
    "UnsupportedFileError",
    "detect_file",
    "extract_file_bundle",
]
