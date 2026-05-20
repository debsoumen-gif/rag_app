# build_chunks_from_pdf_json.py

import json
from pathlib import Path
from typing import Iterable, Tuple, Any, Dict

from text_cleaning import clean_text_basic


def iter_pdf_json_docs(json_path: Path) -> Iterable[Tuple[int, str, Dict[str, Any]]]:
    """
    Yields (index, text, metadata) from a PDF-derived JSON.
    Adjust this to match your actual JSON schema.
    """
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Case 1: list of items
    if isinstance(data, list):
        for i, item in enumerate(data):
            text = item.get("text") or item.get("content") or ""
            meta = {k: v for k, v in item.items() if k != "text" and k != "content"}
            yield i, text, meta

    # Case 2: object with "pages"
    elif isinstance(data, dict) and "pages" in data:
        for page in data["pages"]:
            idx = page.get("page_number", 0)
            text = page.get("text", "")
            meta = {k: v for k, v in page.items() if k != "text"}
            yield idx, text, meta

    else:
        # Fallback: treat whole object as one doc
        text = data.get("text", "") if isinstance(data, dict) else ""
        yield 0, text, {}


def build_pdf_chunks_from_json_file(
    json_path: Path,
    source_name: str,
    chunk_size: int = 280,
    overlap: int = 80,
) -> list[dict]:
    """
    Build semantic-ish chunks for shastra PDFs:
    smaller chunks (e.g. 250–300 tokens) for verses + purports.
    """
    chunks: list[dict] = []
    buffer_tokens: list[str] = []
    meta_template = {"file": source_name, "type": "shastra"}

    for idx, raw_text, meta in iter_pdf_json_docs(json_path):
        cleaned = clean_text_basic(raw_text)
        if not cleaned:
            continue

        tokens = cleaned.split()
        for tok in tokens:
            buffer_tokens.append(tok)
            if len(buffer_tokens) >= chunk_size:
                text = " ".join(buffer_tokens).strip()
                chunks.append(
                    {
                        "text": text,
                        "file": source_name,
                        "index": len(chunks),
                        "authority": 1,
                        "metadata": {
                            **meta_template,
                            **meta,
                            "segment_index": idx,
                        },
                    }
                )
                # overlap
                buffer_tokens = buffer_tokens[-overlap:]

    if buffer_tokens:
        text = " ".join(buffer_tokens).strip()
        chunks.append(
            {
                "text": text,
                "file": source_name,
                "index": len(chunks),
                "authority": 1,
                "metadata": {
                    **meta_template,
                    "segment_index": "tail",
                },
            }
        )

    return chunks
