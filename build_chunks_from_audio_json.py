# build_chunks_from_audio_json.py

import json
from pathlib import Path
from typing import Iterable, Tuple, Any, Dict

from text_cleaning import clean_text_basic


def iter_audio_json_docs(json_path: Path) -> Iterable[Tuple[int, str, Dict[str, Any]]]:
    """
    Yields (index, text, metadata) from an MP3-transcript JSON.
    Adjust this to match your actual JSON schema.
    """
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Common case: list of segments
    if isinstance(data, list):
        for i, seg in enumerate(data):
            text = seg.get("text") or seg.get("content") or ""
            meta = {k: v for k, v in seg.items() if k not in ("text", "content")}
            yield i, text, meta

    # Fallback: single object with "segments"
    elif isinstance(data, dict) and "segments" in data:
        for i, seg in enumerate(data["segments"]):
            text = seg.get("text", "")
            meta = {k: v for k, v in seg.items() if k != "text"}
            yield i, text, meta

    else:
        # Fallback: treat whole object as one segment
        text = data.get("text", "") if isinstance(data, dict) else ""
        yield 0, text, {}


def build_audio_chunks_from_json_file(
    json_path: Path,
    source_name: str,
    chunk_size: int = 420,
    overlap: int = 120,
) -> list[dict]:
    """
    Build chunks for lectures:
    slightly larger chunks (e.g. 400–450 tokens) for natural speech.
    """
    chunks: list[dict] = []
    buffer_tokens: list[str] = []
    meta_template = {"file": source_name, "type": "lecture"}

    for idx, raw_text, meta in iter_audio_json_docs(json_path):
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
