from pathlib import Path
from typing import Any

from .chunker import chunk_documents
from .document_loader import load_documents
from .embedder import GeminiEmbedder
from .generator import GeminiGenerator
from .prompt_builder import build_prompt
from .retriever import Retriever
from .text_cleaner import clean_text
from .vector_store import VectorStore
from .document_loader import load_document, load_documents


class RAGPipeline:
    def __init__(
        self,
        embedder: GeminiEmbedder,
        generator: GeminiGenerator,
        chunk_size: int,
        chunk_overlap: int,
        top_k: int,
    ) -> None:
        self.embedder = embedder
        self.generator = generator
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.vector_store: VectorStore | None = None

    def index_documents(self, documents_dir: Path, index_dir: Path) -> int:
        """Load, clean, chunk, embed, and persist all supported documents."""
        documents = load_documents(documents_dir)
        for document in documents:
            document["text"] = clean_text(document["text"])

        chunks = chunk_documents(
            documents,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not chunks:
            raise ValueError(
                f"No extractable text found in {documents_dir}. "
                "Add a text-based PDF or TXT file."
            )

        vectors = self.embedder.embed_documents([chunk["text"] for chunk in chunks])
        if len(vectors) != len(chunks):
            raise RuntimeError("Embedding count does not match chunk count.")

        store = VectorStore()
        store.add(vectors, chunks)
        store.save(index_dir)
        self.vector_store = store
        return len(chunks)

    def add_document(self, file_path: Path, index_dir: Path) -> int:
        """Add one PDF or TXT document to the existing index."""

        file_path = file_path.expanduser().resolve()

        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(f"Document not found: {file_path}")

        # Load the existing index.
        if self.vector_store is None:
            try:
                self.load_index(index_dir)
            except FileNotFoundError:
                self.vector_store = VectorStore()

        # Prevent adding the same document twice.
        source_path = str(file_path)

        for record in self.vector_store.records:
            if record.get("source_path") == source_path:
                raise ValueError("This document is already indexed.")

        # Load and clean the document.
        documents = load_document(file_path)

        for document in documents:
            document["text"] = clean_text(document["text"])

        # Split into chunks.
        chunks = chunk_documents(
            documents,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        if not chunks:
            raise ValueError("No extractable text found in this document.")

        # Generate embeddings.
        vectors = self.embedder.embed_documents(
            [chunk["text"] for chunk in chunks]
        )

        if len(vectors) != len(chunks):
            raise RuntimeError("Embedding count does not match chunks.")

        # Append to existing vector store.
        self.vector_store.add(vectors, chunks)

        # Save updated index.
        self.vector_store.save(index_dir)

        return len(chunks)


    def load_index(self, index_dir: Path) -> int:
        self.vector_store = VectorStore.load(index_dir)
        return len(self.vector_store)

    def ask(self, question: str) -> dict[str, Any]:
        """Retrieve relevant chunks and generate a grounded answer."""
        if self.vector_store is None:
            raise RuntimeError("No index loaded. Index documents before asking questions.")
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        query_vector = self.embedder.embed_query(question)
        retrieved = Retriever(self.vector_store).retrieve(
            query_vector, top_k=self.top_k
        )
        prompt = build_prompt(question, retrieved)
        answer = self.generator.generate(prompt)
        return {"answer": answer, "sources": retrieved}
