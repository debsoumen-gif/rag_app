import re
from typing import List

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100


def split_into_paragraphs(text: str) -> List[str]:
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def split_into_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in parts if s.strip()]


def semantic_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = text.replace("\r\n", "\n")

    # If blank lines exist → treat as paragraphs
    if "\n\n" in text:
        units = split_into_paragraphs(text)
    else:
        units = split_into_sentences(text)

    chunks = []
    current = ""

    for unit in units:
        if len(current) + len(unit) + 1 > chunk_size:
            if current:
                chunks.append(current.strip())
            current = unit
        else:
            current = (current + " " + unit).strip()

    if current:
        chunks.append(current.strip())

    # Add overlap
    if overlap > 0 and len(chunks) > 1:
        overlapped = []
        for i, ch in enumerate(chunks):
            if i == 0:
                overlapped.append(ch)
            else:
                prev = chunks[i - 1]
                tail = prev[-overlap:]
                merged = (tail + " " + ch).strip()
                overlapped.append(merged)
        chunks = overlapped

    return chunks
