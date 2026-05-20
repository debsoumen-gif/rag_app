# build_faiss.py

import json
from pathlib import Path
import numpy as np
from local_embeddings import get_local_embedding
from vectorstore_faiss import create_empty_index, add_vectors, save_faiss

BASE = Path(__file__).resolve().parent
CHUNKS_PATH = BASE / "data" / "chunks.json"

def main():
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(chunks)} chunks")

    vectors = [get_local_embedding(c["text"]) for c in chunks]

    dim = len(vectors[0])
    index = create_empty_index(dim)

    add_vectors(index, vectors)

    save_faiss(index, chunks)
    print("FAISS index built successfully.")

if __name__ == "__main__":
    main()
