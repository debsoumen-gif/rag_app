# rag_quality_tools/inspect_metadata.py
import json
from collections import Counter
from pathlib import Path

CHUNKS_PATH = Path("clean_chunks.json")

def main():
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    type_counter = Counter()
    file_counter = Counter()
    source_counter = Counter()

    for ch in chunks:
        meta = ch.get("metadata", {})
        type_counter[meta.get("type", "unknown")] += 1
        file_counter[ch.get("file", "unknown")] += 1
        source_counter[meta.get("source", ch.get("file", "unknown"))] += 1

    print("\nChunks by type:")
    for k, v in type_counter.items():
        print(f"  {k}: {v}")

    print("\nChunks by file:")
    for k, v in file_counter.items():
        print(f"  {k}: {v}")

    print("\nChunks by source:")
    for k, v in source_counter.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
