import pickle
from pathlib import Path
from typing import List, Dict, Any

BASE = Path(__file__).resolve().parent
BM25_INDEX_PATH = BASE / "data" / "bm25_index.pkl"

_bm25 = None
_docs = None

def load_bm25():
    global _bm25, _docs
    if _bm25 is None:
        with open(BM25_INDEX_PATH, "rb") as f:
            data = pickle.load(f)
        _bm25 = data["bm25"]
        _docs = data["docs"]
    return _bm25, _docs

def search_bm25(query: str, k: int = 50) -> List[Dict[str, Any]]:
    bm25, docs = load_bm25()
    tokens = query.split()
    scores = bm25.get_scores(tokens)

    indexed = list(enumerate(scores))
    indexed.sort(key=lambda x: x[1], reverse=True)
    top = indexed[:k]

    results = []
    for idx, score in top:
        results.append({"idx": idx, "score": float(score)})
    return results
