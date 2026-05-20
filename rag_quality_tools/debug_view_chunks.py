# rag_quality_tools/debug_view_chunks.py
import json
import random
from pathlib import Path

CHUNKS_PATH = Path("clean_chunks.json")

def main():
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Total chunks: {len(chunks)}")

    sample = random.sample(chunks, min(10, len(chunks)))

    for i, ch in enumerate(sample, 1):
        print("=" * 80)
        print(f"[{i}] index={ch.get('index')} file={ch.get('file')}")
        print(f"metadata={ch.get('metadata')}")
        print("-" * 80)
        print(ch["text"][:800])
        print()

if __name__ == "__main__":
    main()
