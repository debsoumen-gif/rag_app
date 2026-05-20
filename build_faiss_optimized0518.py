# build_faiss.py  (Ultra-Optimized for 8GB RAM + Progress Bar + Streaming)

import json
from pathlib import Path
import numpy as np
from tqdm import tqdm
from local_embeddings import get_local_embedding
from vectorstore_faiss import create_empty_index, save_faiss

BASE = Path(__file__).resolve().parent
CHUNKS_PATH = BASE / "data" / "chunks.json"

# Safe batch size for 8GB RAM
BATCH_SIZE = 32

def main():
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    total = len(chunks)
    print(f"Loaded {total} chunks")

    # Determine embedding dimension
    test_vec = get_local_embedding(chunks[0]["text"])
    dim = len(test_vec)

    index = create_empty_index(dim)

    print("\nEmbedding & adding to FAISS (streaming mode, low memory)...\n")

    for i in tqdm(range(0, total, BATCH_SIZE), desc="Processing"):
        batch = chunks[i:i + BATCH_SIZE]
        texts = [c["text"] for c in batch]

        # Embed batch (CPU-friendly)
        vectors = [get_local_embedding(t) for t in texts]
        vectors = np.array(vectors, dtype="float32")

        # Add directly to FAISS
        index.add(vectors)

    print("\nSaving FAISS index and metadata...")
    save_faiss(index, chunks)

    print("\n✅ FAISS index built successfully.")
    print(f"Total chunks: {total}")
    print(f"Embedding dimension: {dim}")

if __name__ == "__main__":
    main()
