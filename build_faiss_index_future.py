from pathlib import Path
from tqdm import tqdm
import numpy as np

from vectorstore_faiss import create_empty_index, add_vectors, save_faiss
from local_embeddings import get_local_embedding

BASE = Path(__file__).resolve().parent
MP3_DIR = BASE / "data" / "transcripts_text"
PDF_DIR = BASE / "data" / "pdf_text"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100


def chunk_text(text: str):
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def load_all_files():
    return list(MP3_DIR.glob("*.txt")) + list(PDF_DIR.glob("*.txt"))


def main():
    files = load_all_files()
    print(f"Found {len(files)} text files")

    all_embeddings = []
    metadata = []

    for file in tqdm(files, desc="Embedding files (gte-large)"):
        text = file.read_text(encoding="utf-8")
        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):
            emb = get_local_embedding(chunk)
            all_embeddings.append(emb)
            metadata.append({
                "file": file.name,
                "chunk_index": i,
                "text": chunk
            })

    dim = len(all_embeddings[0])
    index = create_empty_index(dim)
    arr = np.array(all_embeddings, dtype="float32")
    add_vectors(index, arr)

    save_faiss(index, metadata)
    print("FAISS index built and saved successfully (gte-large).")


if __name__ == "__main__":
    main()
