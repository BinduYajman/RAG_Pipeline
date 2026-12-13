import re


def clean_text(text: str) -> str:
    """Normalize line endings and repeated whitespace without rewriting meaning."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
