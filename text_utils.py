"""Text preparation utilities for document retrieval."""


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Split text into overlapping character windows without dropping content.

    Adjacent windows share ``chunk_overlap`` characters so information near a
    boundary remains available in both windows. Windows containing only
    whitespace are omitted because they cannot provide useful retrieval context.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size - 1")
    if not text.strip():
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - chunk_overlap
    return chunks
