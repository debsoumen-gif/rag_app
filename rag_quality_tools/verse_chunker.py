# rag_quality_tools/verse_chunker.py
import json
from pathlib import Path
from text_cleaning import clean_text_basic

def build_verse_chunks(json_path: Path, source_name: str):
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = []

    for i, item in enumerate(data):
        parts = []

        for key in ("text", "translation", "purport"):
            if key in item and item[key]:
                parts.append(clean_text_basic(item[key]))

        full = " ".join(parts).strip()
        if not full:
            continue

        chunks.append(
            {
                "text": full,
                "file": source_name,
                "index": len(chunks),
                "authority": 1,
                "metadata": {
                    "type": "shastra",
                    "chapter": item.get("chapter"),
                    "verse": item.get("verse"),
                    "source": source_name,
                    "segment_index": i,
                },
            }
        )

    return chunks
