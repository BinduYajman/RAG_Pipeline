from typing import Any
from uuid import uuid4


def chunk_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[dict[str, Any]]:
    
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    chunks: list[dict[str, Any]] = []
    step = chunk_size - chunk_overlap

    for document in documents:
        text = document["text"].strip()
        if not text:
            continue

        start = 0
        while start < len(text):
            chunk_text = text[start : start + chunk_size].strip()
            if chunk_text:
                chunks.append(
                    {
                        "chunk_id": str(uuid4()),
                        "text": chunk_text,
                        "source": document["source"],
                        "source_path": document.get("source_path", document["source"]),
                        "page": document.get("page"),
                        "start_char": start,
                        "end_char": min(start + chunk_size, len(text)),
                    }
                )
            if start + chunk_size >= len(text):
                break
            start += step

    return chunks
