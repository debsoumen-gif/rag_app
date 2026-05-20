# build_bm25.py — Clean BM25 Builder (Option 2)
# Generated: 2026-05-18 17:42 (Paramus, NJ)

import json
import pickle
from pathlib import Path
from rank_bm25 import BM25Okapi

BASE = Path(__file__).resolve().parent
METADATA_PATH = BASE / "data" / "metadata.json"
BM25_INDEX_PATH = BASE / "data" / "bm25_index.pkl"

def build_bm25():
    # Load metadata (contains chunk texts)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(metadata)} chunks")

    # Build corpus
    corpus = [m["text"].lower().split() for m in metadata]

    # Build BM25
    bm25 = BM25Okapi(corpus)

    # Save ONLY the BM25 object (clean)
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25, f)

    print("BM25 index rebuilt successfully (clean BM25Okapi object).")

if __name__ == "__main__":
    build_bm25()
