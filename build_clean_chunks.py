# build_clean_chunks.py — unified JSON loader for PDFs + MP3 transcripts

import json
from pathlib import Path

from build_chunks_from_pdf_json import build_pdf_chunks_from_json_file
from build_chunks_from_audio_json import build_audio_chunks_from_json_file

TRANSCRIPTS_DIR = Path("data/transcripts_json")
OUTPUT = Path("clean_chunks.json")

def main():
    all_chunks = []

    if not TRANSCRIPTS_DIR.exists():
        raise FileNotFoundError("Folder data/transcripts_json does not exist!")

    for json_path in sorted(TRANSCRIPTS_DIR.glob("*.json")):
        name = json_path.name.lower()

        # Detect MP3 transcript JSON
        if name.endswith(".mp3.json"):
            print(f"[AUDIO] {json_path.name}")
            chunks = build_audio_chunks_from_json_file(json_path, json_path.name)
            all_chunks.extend(chunks)

        # Otherwise treat as PDF JSON (shastra)
        else:
            print(f"[PDF] {json_path.name}")
            chunks = build_pdf_chunks_from_json_file(json_path, json_path.name)
            all_chunks.extend(chunks)

    # Reindex
    for i, ch in enumerate(all_chunks):
        ch["index"] = i

    print(f"Total clean chunks: {len(all_chunks)}")

    with OUTPUT.open("w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"Saved clean chunks to {OUTPUT}")

if __name__ == "__main__":
    main()
