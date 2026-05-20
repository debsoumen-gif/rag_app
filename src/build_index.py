import os
import json
import pickle
from pathlib import Path
from typing import List

import faiss
from sentence_transformers import SentenceTransformer

from .ingest_mp3 import ingest_mp3_json
from .ingest_pdf import ingest_pdf_json
from .schema import DocChunk

# -----------------------------
# CONFIG
# -----------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_PATH = "vector_store/faiss.index"
META_PATH = "vector_store/metadata.pkl"

def load_all_mp3_chunks(mp3_dir: str) -> List[DocChunk]:
    chunks = []
    for file in os.listdir(mp3_dir):
        if not file.endswith(".json"):
            continue
        path = os.path.join(mp3_dir, file)
        # You can later detect teacher/work from filename
        c = ingest_mp3_json(path, teacher="Prabhupada", work=file)
        chunks.extend(c)
    return chunks

def load_all_pdf_chunks(pdf_dir: str) -> List[DocChunk]:
    chunks = []
    for file in os.listdir(pdf_dir):
        if not file.endswith(".json"):
            continue
        path = os.path.join(pdf_dir, file)
        c = ingest_pdf_json(path, work=file, teacher="unknown")
        chunks.extend(c)
    return chunks

def build_index():
    print("Loading embedding model...")
    model = SentenceTransformer(EMBED_MODEL)

    print("Loading MP3 chunks...")
    mp3_chunks = load_all_mp3_chunks("data/mp3_json")
    print(f"Loaded {len(mp3_chunks)} MP3 chunks")

    print("Loading PDF chunks...")
    pdf_chunks = load_all_pdf_chunks("data/pdf_json")
    print(f"Loaded {len(pdf_chunks)} PDF chunks")

    all_chunks = mp3_chunks + pdf_chunks
    print(f"Total chunks: {len(all_chunks)}")

    # -----------------------------
    # EMBEDDINGS
    # -----------------------------
    texts = [c.text for c in all_chunks]
    print("Embedding all chunks...")
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)

    # -----------------------------
    # BUILD FAISS INDEX
    # -----------------------------
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    # -----------------------------
    # SAVE INDEX + METADATA
    # -----------------------------
    os.makedirs("vector_store", exist_ok=True)

    print("Saving FAISS index...")
    faiss.write_index(index, INDEX_PATH)

    print("Saving metadata...")
    with open(META_PATH, "wb") as f:
        pickle.dump(all_chunks, f)

    print("Index build complete.")

if __name__ == "__main__":
    build_index()
