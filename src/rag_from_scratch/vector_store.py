import json
from pathlib import Path
from typing import Any

import numpy as np


class VectorStore:
    def __init__(self) -> None:
        self.vectors = np.empty((0, 0), dtype=np.float32)
        self.records: list[dict[str, Any]] = []

    def add(self, vectors: list[list[float]], records: list[dict[str, Any]]) -> None:
        if len(vectors) != len(records):
            raise ValueError("The number of vectors must match the number of records.")
        if not vectors:
            return

        new_vectors = np.asarray(vectors, dtype=np.float32)
        if new_vectors.ndim != 2:
            raise ValueError("Embeddings must form a 2D matrix.")
        if not np.isfinite(new_vectors).all():
            raise ValueError("Embeddings contain non-finite values.")

        if self.vectors.size == 0:
            self.vectors = new_vectors
        else:
            if self.vectors.shape[1] != new_vectors.shape[1]:
                raise ValueError("Embedding dimensions do not match the existing index.")
            self.vectors = np.vstack((self.vectors, new_vectors))

        self.records.extend(records)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "vectors.npz", vectors=self.vectors)
        (directory / "records.json").write_text(
            json.dumps(self.records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        vectors_path = directory / "vectors.npz"
        records_path = directory / "records.json"
        if not vectors_path.exists() or not records_path.exists():
            raise FileNotFoundError("No saved index found. Run indexing first.")

        store = cls()
        with np.load(vectors_path) as data:
            store.vectors = data["vectors"].astype(np.float32)
        store.records = json.loads(records_path.read_text(encoding="utf-8"))

        if len(store.vectors) != len(store.records):
            raise ValueError("Saved index is inconsistent: vectors and records differ.")
        return store

    def __len__(self) -> int:
        return len(self.records)
