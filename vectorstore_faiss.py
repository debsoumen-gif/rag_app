import faiss
import numpy as np
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
INDEX_PATH = BASE / "data" / "faiss.faiss"        # your actual file
META_PATH = BASE / "data" / "metadata.json"       # your actual metadata file

def save_faiss(index, metadata):
    faiss.write_index(index, str(INDEX_PATH))
    META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

def load_faiss():
    index = faiss.read_index(str(INDEX_PATH))
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    return index, metadata

def create_empty_index(dim: int):
    return faiss.IndexFlatL2(dim)

def add_vectors(index, vectors):
    arr = np.array(vectors).astype("float32")
    index.add(arr)
