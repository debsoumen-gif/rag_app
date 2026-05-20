import json
import hashlib
import numpy as np
from pathlib import Path
from tqdm import tqdm

from vectorstore_faiss import create_empty_index, add_vectors, save_faiss
from local_embeddings import get_local_embedding

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
DATA_DIR = ROOT / "data"

JSON_DIR = DATA_DIR / "transcripts_json"   # Unified folder for ALL JSON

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
    done = {}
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

    json_files = list(JSON_DIR.glob("*.json"))
    print(f"Found {len(json_files)} JSON transcript files")

    old_index = load_file_index()
    new_index = {}

    checkpoint = load_checkpoint()
    print(f"Loaded {len(checkpoint)} checkpoint entries")

    # -----------------------------------------------------
    # Process ALL JSON files (PDF or MP3)
    # -----------------------------------------------------
    for json_file in tqdm(json_files, desc="Embedding JSON transcripts"):
        meta = file_metadata(json_file)
        new_index[json_file.name] = meta

        data = json.loads(json_file.read_text(encoding="utf-8"))

        # PDF-style JSON
        if "pages" in data:
            for p in data["pages"]:
                text = p.get("text", "").strip()
                uid = p.get("uid")
                if not text or not uid:
                    continue

                chunk_hash = sha256(text)
                if uid in checkpoint and checkpoint[uid] == chunk_hash:
                    continue

                emb = get_local_embedding(text)
                append_checkpoint(uid, chunk_hash, emb, text, json_file.name)

        # MP3-style JSON
        elif "segments" in data:
            for seg in data["segments"]:
                text = seg.get("text", "").strip()
                uid = seg.get("uid")
                if not text or not uid:
                    continue

                chunk_hash = sha256(text)
                if uid in checkpoint and checkpoint[uid] == chunk_hash:
                    continue

                emb = get_local_embedding(text)
                append_checkpoint(uid, chunk_hash, emb, text, json_file.name)

        else:
            print(f"WARNING: Unknown JSON format in {json_file.name}")

    # Save updated file index
    save_file_index(new_index)

    # -----------------------------------------------------
    # Build FAISS index from checkpoint
    # -----------------------------------------------------
    print("Building FAISS index from checkpoint...")

    embeddings = []
    metadata = []

    if not CHECKPOINT_FILE.exists():
        print("No checkpoint file found, nothing to index.")
        return

    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            embeddings.append(entry["embedding"])
            metadata.append(
                {
                    "uid": entry["uid"],
                    "file": entry["file"],
                    "text": entry["text"],
                }
            )

    if not embeddings:
        print("No embeddings found in checkpoint, nothing to index.")
        return

    dim = len(embeddings[0])
    index = create_empty_index(dim)
    arr = np.array(embeddings, dtype="float32")
    add_vectors(index, arr)

    save_faiss(index, metadata)
    print("FAISS index built successfully (unified JSON ingestion).")


if __name__ == "__main__":
    main()
