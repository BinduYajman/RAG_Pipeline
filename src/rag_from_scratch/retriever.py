from typing import Any

import numpy as np

from .vector_store import VectorStore


def cosine_similarity(query_vector: list[float], matrix: np.ndarray) -> np.ndarray:
    """Return cosine similarity between one query vector and every matrix row."""
    query = np.asarray(query_vector, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("The stored vectors must be a 2D matrix.")
    if matrix.shape[1] != query.shape[0]:
        raise ValueError("Query and document embedding dimensions do not match.")

    query_norm = np.linalg.norm(query)
    row_norms = np.linalg.norm(matrix, axis=1)
    denominator = row_norms * query_norm

    scores = np.zeros(matrix.shape[0], dtype=np.float32)
    valid = denominator > 0
    scores[valid] = (matrix[valid] @ query) / denominator[valid]
    return scores


class Retriever:
    def __init__(self, vector_store: VectorStore) -> None:
        self.vector_store = vector_store

    def retrieve(
        self, query_vector: list[float], top_k: int = 4
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if len(self.vector_store) == 0:
            return []

        scores = cosine_similarity(query_vector, self.vector_store.vectors)
        indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for index in indices:
            record = dict(self.vector_store.records[int(index)])
            record["score"] = float(scores[index])
            results.append(record)
        return results
