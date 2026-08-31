from __future__ import annotations

"""Fail if restricted data or machine-specific secrets enter the release."""

import re
import sys
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[1]

BANNED_SUFFIXES = {
    ".csv",
    ".tsv",
    ".parquet",
    ".feather",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".gpkg",
    ".shp",
    ".shx",
    ".dbf",
    ".prj",
    ".geojson",
    ".tif",
    ".tiff",
    ".vrt",
    ".xlsx",
    ".xls",
    ".ipynb",
}

BANNED_DIRECTORY_SUFFIXES = {".gdb"}

TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".txt",
    ".cff",
    ".yml",
    ".yaml",
    ".toml",
    ".json",
    ".gitignore",
}

SENSITIVE_TEXT_PATTERNS = {
    "absolute Windows path": re.compile(r"(?i)\b[A-Z]:[\\/]{1,2}(?![\\/])"),
    "email address": re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "generic assigned secret": re.compile(
        r"(?i)\b(?:api[_-]?key|access[_-]?token|password|secret)\s*=\s*['\"][^'\"]+['\"]"
    ),
}


def iter_release_files() -> list[Path]:
    ignored_parts = {".git", "__pycache__", ".pytest_cache", ".gdal_pam"}
    return sorted(
        path
        for path in REPOSITORY.rglob("*")
        if path.is_file() and not any(part in ignored_parts for part in path.parts)
    )


def main() -> int:
    findings: list[str] = []

    for directory in REPOSITORY.rglob("*"):
        if directory.is_dir() and directory.suffix.lower() in BANNED_DIRECTORY_SUFFIXES:
            findings.append(f"banned data directory: {directory.relative_to(REPOSITORY)}")

    for path in iter_release_files():
        relative = path.relative_to(REPOSITORY)
        suffix = path.suffix.lower()
        if suffix in BANNED_SUFFIXES:
            findings.append(f"banned data file: {relative}")
            continue

        if suffix in TEXT_SUFFIXES or path.name == ".gitignore":
            text = path.read_text(encoding="utf-8", errors="replace")
            for label, pattern in SENSITIVE_TEXT_PATTERNS.items():
                if pattern.search(text):
                    findings.append(f"{label}: {relative}")

    if findings:
        print("PUBLIC RELEASE AUDIT: FAILED", file=sys.stderr)
        for finding in findings:
            print(f"- {finding}", file=sys.stderr)
        return 1

    print("PUBLIC RELEASE AUDIT: PASSED")
    print(f"Scanned {len(iter_release_files())} files.")
    print("No coordinate-bearing data files, restricted databases, absolute paths, or secrets found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
