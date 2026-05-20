# upgrade_chunks_with_authority.py — Updated: 2026-05-19 11:05 AM
# Adds `authority` field to each chunk in data/chunks.json based on content

import json
import os

DATA_DIR = "data"
CHUNKS_PATH = os.path.join(DATA_DIR, "chunks.json")
OUTPUT_PATH = os.path.join(DATA_DIR, "chunks_with_authority.json")


def detect_authority(text: str, file_name: str) -> int:
    """
    Returns authority level:
    1 = highest (Gita, Bhagavatam, CC, realized lectures, saintly commentaries)
    2 = medium (Upanishads, Puranas, Ramayana)
    3 = lowest (general talks, motivational, non-scriptural)
    """
    t = (text or "").lower()
    f = (file_name or "").lower()

    # Authority 1 — Gita, Bhagavatam, CC, realized lectures
    if any(k in t or k in f for k in [
        "bhagavad-gita", "bhagavad gita", "bg_",
        "srimad-bhagavatam", "srimad bhagavatam", "sb ",
        "bhagavatam", "canto 1", "canto 2", "canto 3",
        "chaitanya-charitamrita", "chaitanya charitamrita", "cc ",
    ]):
        return 1

    # Lectures by realized teachers (heuristic: Prabhupada / Srila etc.)
    if any(k in t for k in ["prabhupada", "srila", "acarya", "acharya"]):
        return 1

    # Authority 2 — Upanishads, Puranas, Ramayana
    if any(k in t or k in f for k in [
        "upanishad", "upanisad",
        "purana", "puran",
        "ramayana", "ramayan", "valmiki",
    ]):
        return 2

    # Authority 3 — general talks / motivational / unknown
    return 3


def main():
    print(f">>> Loading chunks from {CHUNKS_PATH}...")
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f">>> Loaded {len(chunks)} chunks")

    updated = []
    for i, ch in enumerate(chunks):
        text = ch.get("text", "")
        file_name = ch.get("file", "")
        authority = detect_authority(text, file_name)
        ch["authority"] = authority
        updated.append(ch)

        if i < 5:
            print(f"[DEBUG] {file_name} -> authority {authority}")

    print(f">>> Writing updated chunks to {OUTPUT_PATH}...")
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(updated, f, ensure_ascii=False, indent=2)

    print(">>> Done. Now replace chunks.json with chunks_with_authority.json when ready.")


if __name__ == "__main__":
    main()
