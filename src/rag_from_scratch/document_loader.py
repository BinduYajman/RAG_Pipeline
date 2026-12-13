from pathlib import Path
from typing import Any

import fitz


def load_document(path: Path) -> list[dict[str, Any]]:
    """Return extracted pages/sections as records with source, page, and text."""
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        records: list[dict[str, Any]] = []
        with fitz.open(path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text")
                if text.strip():
                    records.append(
                        {
                            "source": path.name,
                            "source_path": str(path.resolve()),
                            "page": page_number,
                            "text": text,
                        }
                    )
        return records

    if suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace")
        return [{
            "source": path.name,
            "source_path": str(path.resolve()),
            "page": None,
            "text": text,
        }] if text.strip() else []

    raise ValueError(f"Unsupported file type: {suffix}. Only PDF and TXT are supported.")


def load_documents(directory: Path) -> list[dict[str, Any]]:
    """Load all supported documents in a directory, in stable filename order."""
    if not directory.exists():
        raise FileNotFoundError(f"Documents directory does not exist: {directory}")

    paths = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt"}
    )
    documents: list[dict[str, Any]] = []
    for path in paths:
        documents.extend(load_document(path))
    return documents
