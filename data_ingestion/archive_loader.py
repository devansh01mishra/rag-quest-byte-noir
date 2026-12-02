"""Safe ZIP archive inspection with traversal and zip-bomb protections."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath


MAX_ARCHIVE_FILES = 200
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 250 * 1024 * 1024  # 250 MB
MAX_COMPRESSION_RATIO = 100.0


class UnsafeArchiveError(ValueError):
    """Raised when a ZIP archive violates traversal, ratio, or size safety checks."""


@dataclass(frozen=True)
class ArchiveEntry:
    """Validated file entry extracted safely from a ZIP archive."""

    relative_path: str
    content: bytes


def _is_safe_member_path(member_name: str) -> bool:
    if not member_name or member_name.startswith(("/", "\\")):
        return False
    if ":" in member_name.split("/")[0]:
        return False
    normalized = member_name.replace("\\", "/")
    parts = PurePosixPath(normalized).parts
    if ".." in parts:
        return False
    return True


def extract_zip_entries(filename: str, content: bytes) -> list[ArchiveEntry]:
    """Safely extract supported entries from a ZIP archive without touching disk."""
    entries: list[ArchiveEntry] = []
    total_uncompressed = 0

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            if len(infos) > MAX_ARCHIVE_FILES:
                raise UnsafeArchiveError(
                    f"Archive '{filename}' exceeds max entry limit ({MAX_ARCHIVE_FILES})."
                )

            for info in infos:
                if not _is_safe_member_path(info.filename):
                    raise UnsafeArchiveError(
                        f"Unsafe archive entry path detected: '{info.filename}'."
                    )

                # Skip symlinks (POSIX mode S_IFLNK = 0o120000 in upper 16 bits of external_attr).
                unix_mode = (info.external_attr >> 16) & 0o170000
                if unix_mode == 0o120000:
                    raise UnsafeArchiveError(
                        f"Symlink archive entries are not permitted: '{info.filename}'."
                    )

                if info.file_size > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                    raise UnsafeArchiveError(
                        f"Archive entry '{info.filename}' exceeds uncompressed size limit."
                    )

                if info.compress_size > 0:
                    ratio = info.file_size / info.compress_size
                    if ratio > MAX_COMPRESSION_RATIO and info.file_size > 1024 * 1024:
                        raise UnsafeArchiveError(
                            f"Suspicious compression ratio ({ratio:.1f}x) in '{info.filename}'."
                        )

                total_uncompressed += info.file_size
                if total_uncompressed > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                    raise UnsafeArchiveError(
                        f"Archive '{filename}' exceeds total uncompressed size limit."
                    )

                member_bytes = zf.read(info)
                rel_path = f"{filename}!{info.filename.replace(chr(92), '/')}"
                entries.append(ArchiveEntry(relative_path=rel_path, content=member_bytes))
    except zipfile.BadZipFile as exc:
        raise UnsafeArchiveError(f"Invalid ZIP archive '{filename}': {exc}") from exc

    return entries
