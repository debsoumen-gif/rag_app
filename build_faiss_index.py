import json
import hashlib
import numpy as np
from pathlib import Path
from tqdm import tqdm

from vectorstore_faiss import create_empty_index, add_vectors, save_faiss
from local_embeddings import get_local_embedding
from semantic_chunker import semantic_chunks  # for MP3 transcripts

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
DATA_DIR = ROOT / "data"

TXT_DIR = DATA_DIR / "transcripts_text"       # MP3 transcript .txt files
PDF_JSON_DIR = DATA_DIR / "transcripts_pdf"   # Your PDF extractor output

CHECKPOINT_FILE = DATA_DIR / "embedding_checkpoint.jsonl"
FILE_INDEX = DATA_DIR / "file_index.json"


# ---------------------------------------------------------
# Utility functions
# ---------------------------------------------------------

def sha256(text: str):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_file_index():
    if not FILE_INDEX.exists():
        return {}
    try:
        return json.loads(FILE_INDEX.read_text(encoding="utf-8"))
    except:
        return {}


def save_file_index(index):
    FILE_INDEX.write_text(json.dumps(index, indent=2), encoding="utf-8")


def file_metadata(path: Path):
    stat = path.stat()
    return {"mtime": stat.st_mtime, "size": stat.st_size}


def load_checkpoint():
    done = {}  # key: uid → hash
    if not CHECKPOINT_FILE.exists():
        return done

    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                done[entry["uid"]] = entry["hash"]
            except:
                continue
    return done


def append_checkpoint(uid, chunk_hash, emb, text, file_name):
    record = {
        "uid": uid,
        "hash": chunk_hash,
        "embedding": emb,
        "text": text,
        "file": file_name,
    }
    with open(CHECKPOINT_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------
# Main ingestion logic
# ---------------------------------------------------------

def main():
    print("CHECKPOINT_FILE =", CHECKPOINT_FILE)

    txt_files = list(TXT_DIR.glob("*.txt"))
    pdf_json_files = list(PDF_JSON_DIR.glob("*.json"))

    print(f"Found {len(txt_files)} TXT transcript files")
    print(f"Found {len(pdf_json_files)} PDF JSON files")

    old_index = load_file_index()
    new_index = {}

    checkpoint = load_checkpoint()
    print(f"Loaded {len(checkpoint)} checkpoint entries")

    # -----------------------------------------------------
    # Process TXT (MP3 transcripts)
    # -----------------------------------------------------
    for file in tqdm(txt_files, desc="Embedding TXT transcripts"):
        meta = file_metadata(file)
        new_index[file.name] = meta

        text = file.read_text(encoding="utf-8")
        chunks = semantic_chunks(text)

        for i, chunk in enumerate(chunks):
            uid = f"{file.stem}_chunk_{i}"
            chunk_hash = sha256(chunk)

            if uid in checkpoint and checkpoint[uid] == chunk_hash:
                continue

            emb = get_local_embedding(chunk)
            append_checkpoint(uid, chunk_hash, emb, chunk, file.name)

    # -----------------------------------------------------
    # Process PDF JSON files (your extractor output)
    # -----------------------------------------------------
    for json_file in tqdm(pdf_json_files, desc="Embedding PDF JSON"):
        meta = file_metadata(json_file)
        new_index[json_file.name] = meta

        data = json.loads(json_file.read_text(encoding="utf-8"))
        pages = data.get("pages", [])

        for p in pages:
            text = p["text"].strip()
            uid = p["uid"]  # stable unique ID from your extractor

            if not text:
                continue

            chunk_hash = sha256(text)

            if uid in checkpoint and checkpoint[uid] == chunk_hash:
                continue

            emb = get_local_embedding(text)
            append_checkpoint(uid, chunk_hash, emb, text, json_file.name)

    # Save updated file index
    save_file_index(new_index)

    # -----------------------------------------------------
    # Build FAISS index from checkpoint
    # -----------------------------------------------------
    print("Building FAISS index from checkpoint...")

    embeddings = []
    metadata = []

    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            embeddings.append(entry["embedding"])
            metadata.append(
                {
                    "uid": entry["uid"],
                    "file": entry["file"],
                    "text": entry["text"],
                }
            )

    dim = len(embeddings[0])
    index = create_empty_index(dim)
    arr = np.array(embeddings, dtype="float32")
    add_vectors(index, arr)

    save_faiss(index, metadata)
    print("FAISS index built successfully (TXT + PDF JSON + chunk hashing).")


if __name__ == "__main__":
    main()
