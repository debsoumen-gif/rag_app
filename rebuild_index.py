# rebuild_index.py — show per-source chunk counts + build FAISS/BM25
# Run: python rebuild_index.py

import json
import pickle
import numpy as np
import faiss
from tqdm import tqdm
from pathlib import Path
from rank_bm25 import BM25Okapi
from datetime import datetime
from embed import embed_text

DATA_DIR = Path("data")
CHUNKS_PATH = Path("data/clean_chunks.json")



def main():
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] rebuild_index.py started")
    print(f"Using chunks file: {CHUNKS_PATH}")

    # ---------------------------------------------------------
    # Load clean chunks
    # ---------------------------------------------------------
    print(">>> Loading clean chunks...")
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    total = len(chunks)
    print(f">>> Total chunks loaded: {total}")

    # ---------------------------------------------------------
    # Show chunk counts per source file
    # ---------------------------------------------------------
    print("\n>>> Chunk counts per source file:")
    counts = {}
    for ch in chunks:
        src = ch.get("source") or ch.get("filename") or "UNKNOWN"
        counts[src] = counts.get(src, 0) + 1

    # Sort by count descending
    for src, cnt in sorted(counts.items(), key=lambda x: x[1], reverse=True):
        print(f"{cnt:6d}  {src}")

    # ---------------------------------------------------------
    # Build embeddings with progress bar
    # ---------------------------------------------------------
    print("\n>>> Building embeddings...")
    embeddings = []

    for ch in tqdm(chunks, desc="Embedding chunks", unit="chunk"):
        emb = embed_text(ch["text"])
        embeddings.append(emb)

    embeddings = np.array(embeddings).astype("float32")

    # ---------------------------------------------------------
    # Build FAISS index
    # ---------------------------------------------------------
    print("\n>>> Building FAISS index...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)

    for i in tqdm(range(0, total, 1000), desc="FAISS add", unit="batch"):
        batch = embeddings[i:i+1000]
        index.add(batch)

    faiss.write_index(index, str(DATA_DIR / "faiss.faiss"))
    print(">>> FAISS index saved.")

    # ---------------------------------------------------------
    # Build BM25 index
    # ---------------------------------------------------------
    print("\n>>> Building BM25 index...")
    tokenized = [ch["text"].lower().split() for ch in chunks]
    bm25 = BM25Okapi(tokenized)

    with open(DATA_DIR / "bm25_index.pkl", "wb") as f:
        pickle.dump(bm25, f)

    print(">>> BM25 index saved.")

    # ---------------------------------------------------------
    # Save chunks.json for querying
    # ---------------------------------------------------------
    with open(DATA_DIR / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print("\n>>> Index rebuild complete!")
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] rebuild_index.py finished")


if __name__ == "__main__":
    main()
