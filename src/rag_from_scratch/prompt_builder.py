from typing import Any


def build_prompt(question: str, retrieved_chunks: list[dict[str, Any]]) -> str:
    """Combine retrieved source text and the question into an instruction prompt."""
    if not retrieved_chunks:
        context = "No relevant document chunks were retrieved."
    else:
        sections = []
        for number, chunk in enumerate(retrieved_chunks, start=1):
            page = chunk.get("page")
            page_label = f", page {page}" if page is not None else ""
            sections.append(
                f"[Source {number}: {chunk.get('source', 'unknown')}{page_label}]\n"
                f"{chunk['text']}"
            )
        context = "\n\n---\n\n".join(sections)

    return f"""You are answering a question using the supplied document context.

Rules:
- Base your answer on the context below.
- Do not invent facts or use unsupported outside knowledge.
- If the context does not contain enough information, say so clearly.
- If useful, mention the source filename and page number.
- Be direct and explain the answer clearly.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""
