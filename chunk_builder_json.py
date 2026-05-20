# chunk_builder_json.py — fixed version with timestamp + source metadata
# Created: 2026-05-19

import json
from pathlib import Path
from datetime import datetime

print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] chunk_builder_json.py started")

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "transcripts_json"   # your actual folder
OUT = BASE / "data" / "clean_chunks.json"


def process_pdf_json(data: dict, default_file: str):
    file_name = data.get("file", default_file)
    pages = data.get("pages", [])

    chunks = []
    for p in pages:
        text = (p.get("text") or "").strip()
        if not text:
            continue

        chunks.append({
            "source": file_name,               # <-- FIXED
            "source_type": "pdf",
            "page_number": p.get("page_number"),
            "chunk_index": p.get("chunk_index"),
            "uid": p.get("uid"),
            "text": text,
        })
    return chunks


def process_audio_json(data: dict, default_file: str):
    file_name = data.get("file", default_file)
    segments = data.get("segments", [])

    chunks = []
    for i, s in enumerate(segments):
        text = (s.get("text") or "").strip()
        if not text:
            continue

        chunks.append({
            "source": file_name,               # <-- FIXED
            "source_type": "audio",
            "start": s.get("start"),
            "end": s.get("end"),
            "chunk_index": i,
            "uid": s.get("uid"),
            "text": text,
        })
    return chunks


def process_json_file(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    default_file = path.name

    if "pages" in data:
        return process_pdf_json(data, default_file)
    elif "segments" in data:
        return process_audio_json(data, default_file)
    else:
        print(f"Skipping {path.name}: no 'pages' or 'segments'")
        return []


def main():
    all_chunks = []

    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Scanning JSON files...")
    for json_file in RAW.glob("*.json"):
        print(f"Processing: {json_file.name}")
        chunks = process_json_file(json_file)
        all_chunks.extend(chunks)

    print(f"Total chunks: {len(all_chunks)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved chunks to {OUT}")
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] chunk_builder_json.py finished")


if __name__ == "__main__":
    main()
