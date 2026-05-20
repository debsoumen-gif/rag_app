import json
import numpy as np
from pathlib import Path
from tqdm import tqdm

from vectorstore_faiss import create_empty_index, add_vectors, save_faiss
from local_embeddings import get_local_embedding
from semantic_chunker import semantic_chunks   # <-- NEW

BASE = Path(__file__).resolve().parent
MP3_DIR = BASE / "data" / "transcripts_text"
PDF_DIR = BASE / "data" / "pdf_text"

CHECKPOINT_FILE = BASE / "data" / "embedding_checkpoint.jsonl"


def load_all_files():
    """Load all .txt files from transcripts and pdf_text folders."""
    return list(MP3_DIR.glob("*.txt")) + list(PDF_DIR.glob("*.txt"))


def load_checkpoint():
    """Load processed chunks from checkpoint file."""
    if not CHECKPOINT_FILE.exists():
        return set()

    done = set()
    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            done.add((entry["file"], entry["chunk_index"]))
    return done


def append_checkpoint(file, chunk_index, emb, text):
    """Append a processed chunk to checkpoint file."""
    with open(CHECKPOINT_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "file": file,
            "chunk_index": chunk_index,
            "embedding": emb,
            "text": text
        }) + "\n")


def main():
    files = load_all_files()
    print(f"Found {len(files)} text files")

    done = load_checkpoint()
    print(f"Resuming from checkpoint: {len(done)} chunks already processed")

    # -------------------------------
    # EMBEDDING PHASE (SAFE + RESUMABLE)
    # -------------------------------
    for file in tqdm(files, desc="Embedding files (gte-large + semantic)"):
        text = file.read_text(encoding="utf-8")

        # Semantic chunking (paragraph-aware + sentence fallback)
        chunks = semantic_chunks(text)

        for i, chunk in enumerate(chunks):
            key = (file.name, i)
            if key in done:
                continue

            emb = get_local_embedding(chunk)
            append_checkpoint(file.name, i, emb, chunk)

    # -------------------------------
    # BUILD FAISS FROM CHECKPOINT
    # -------------------------------
    print("Building FAISS index from checkpoint...")

    embeddings = []
    metadata = []

    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            embeddings.append(entry["embedding"])
            metadata.append({
                "file": entry["file"],
                "chunk_index": entry["chunk_index"],
                "text": entry["text"]
            })

    dim = len(embeddings[0])
    index = create_empty_index(dim)
    arr = np.array(embeddings, dtype="float32")
    add_vectors(index, arr)

    save_faiss(index, metadata)
    print("FAISS index built and saved successfully (gte-large, semantic, safe mode).")


if __name__ == "__main__":
    main()
