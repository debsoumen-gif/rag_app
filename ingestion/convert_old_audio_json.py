import os
import json
import textwrap
from pathlib import Path
from datetime import datetime

OLD_DIR = Path("data/transcripts_audio")
NEW_DIR = Path("data/transcripts_audio_converted")

# Create output folder
NEW_DIR.mkdir(parents=True, exist_ok=True)

# How big each chunk should be (characters)
CHUNK_SIZE = 800


def chunk_text(text, size=CHUNK_SIZE):
    """Split long text into smaller chunks."""
    return textwrap.wrap(text, size)


def convert_file(path):
    with open(path, "r", encoding="utf-8") as f:
        old = json.load(f)

    file_name = old.get("file", path.stem)
    full_text = old.get("text", "").strip()

    if not full_text:
        print(f"⚠️ Skipping empty transcript: {path.name}")
        return

    # Split into chunks
    chunks = chunk_text(full_text)

    segments = []
    fake_start = 0.0
    fake_step = 5.0  # pretend each chunk is 5 seconds long

    for i, chunk in enumerate(chunks):
        start = fake_start
        end = start + fake_step
        uid = f"{int(start*1000)}_{int(end*1000)}_{i}"

        segments.append({
            "start": start,
            "end": end,
            "text": chunk,
            "uid": uid
        })

        fake_start = end

    new_json = {
        "file": file_name,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "segments": segments
    }

    out_path = NEW_DIR / path.name
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(new_json, f, indent=2)

    print(f"✔ Converted: {path.name} → {out_path}")


def main():
    print("🔄 Converting old audio transcripts...")
    for file in OLD_DIR.glob("*.json"):
        convert_file(file)
    print("\n🎉 Done! Converted files are in:", NEW_DIR)


if __name__ == "__main__":
    main()
