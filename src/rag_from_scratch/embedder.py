import time
from typing import Any

from google import genai
from google.genai import types


class GeminiEmbedder:
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        batch_size: int = 32,
    ) -> None:
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.batch_size = batch_size

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        response = self.client.models.embed_content(
            model=self.model,
            contents=texts,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        embeddings = getattr(response, "embeddings", None)
        if not embeddings:
            raise RuntimeError("Gemini returned an empty embedding response.")
        return [list(item.values) for item in embeddings]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks in batches using the retrieval-document task."""
        results: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            results.extend(self._embed_batch(batch, "RETRIEVAL_DOCUMENT"))
            if start + self.batch_size < len(texts):
                time.sleep(0.2)
        return results

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query using the retrieval-query task."""
        return self._embed_batch([text], "RETRIEVAL_QUERY")[0]
