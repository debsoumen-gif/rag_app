import json
import pickle
from pathlib import Path
from rank_bm25 import BM25Okapi

BASE = Path(__file__).resolve().parent
CHECKPOINT_FILE = BASE / "data" / "embedding_checkpoint.jsonl"
BM25_INDEX_PATH = BASE / "data" / "bm25_index.pkl"

def build_bm25():
    docs = []
    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            text = entry["text"]
            docs.append(text)

    tokenized_docs = [d.split() for d in docs]
    bm25 = BM25Okapi(tokenized_docs)

    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "docs": docs}, f)

    print(f"BM25 index built over {len(docs)} chunks")

if __name__ == "__main__":
    build_bm25()
