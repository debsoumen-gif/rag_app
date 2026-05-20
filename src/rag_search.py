# rag_search.py — Clean Hybrid RAG Search
# FAISS + BM25 + Authority + Source Priority

import json
import pickle
import faiss
from rank_bm25 import BM25Okapi
from embed import embed_text as embed_query

DATA_DIR = "data"

print(">>> rag_search.py: starting import")

# ---------------------------------------------------------
# Load chunks (with metadata + authority)
# ---------------------------------------------------------
print(">>> Loading chunks.json...")
with open(f"{DATA_DIR}/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)
print(f">>> Loaded {len(chunks)} chunks")

# ---------------------------------------------------------
# Load FAISS index
# ---------------------------------------------------------
print(">>> Loading FAISS index...")
faiss_index = faiss.read_index(f"{DATA_DIR}/faiss.faiss")
print(">>> FAISS loaded")

# ---------------------------------------------------------
# Load BM25 index
# ---------------------------------------------------------
print(">>> Loading BM25 index...")
with open(f"{DATA_DIR}/bm25_index.pkl", "rb") as f:
    bm25 = pickle.load(f)
print(">>> BM25 loaded")

print(">>> rag_search.py: import complete")


# ---------------------------------------------------------
# Authority weighting
# ---------------------------------------------------------
def _authority_weight(level: int) -> float:
    """
    Map authority level to numeric weight.
    1 = highest (śāstra)
    2 = medium (lectures)
    3 = lowest (misc)
    """
    if level == 1:
        return 1.0
    if level == 2:
        return 0.6
    return 0.2


# ---------------------------------------------------------
# Source priority (śāstra > lecture)
# ---------------------------------------------------------
def _source_priority(meta: dict) -> float:
    """
    Boost śāstra over lectures.
    """
    t = meta.get("type", "").lower()

    if t == "shastra":
        return 1.0
    if t == "lecture":
        return 0.7
    return 0.4


# ---------------------------------------------------------
# Hybrid Search
# ---------------------------------------------------------
def search_hybrid(
    query: str,
    final_top_k: int = 3,
    faiss_top_k: int = 30,
    w_semantic: float = 0.75,
    w_authority: float = 0.15,
    w_source: float = 0.10,
):
    """
    Hybrid search:
    - FAISS semantic similarity
    - BM25 keyword scoring (optional)
    - Authority weighting
    - Source priority (śāstra > lecture)

    final_score = (
        0.75 * semantic +
        0.15 * authority_weight +
        0.10 * source_priority
    )
    """

    # -----------------------------------------------------
    # Semantic (FAISS)
    # -----------------------------------------------------
    q_emb = embed_query(query).reshape(1, -1).astype("float32")
    distances, indices = faiss_index.search(q_emb, faiss_top_k)

    semantic_scores = {}
    for rank, idx in enumerate(indices[0]):
        semantic_scores[int(idx)] = float(-distances[0][rank])  # invert L2 distance

    # -----------------------------------------------------
    # Keyword (BM25) — optional
    # -----------------------------------------------------
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)

    # -----------------------------------------------------
    # Combine scores
    # -----------------------------------------------------
    combined = {}

    for i in range(len(chunks)):
        ch = chunks[i]
        meta = ch.get("metadata", {})

        semantic = semantic_scores.get(i, 0.0)
        authority = _authority_weight(ch.get("authority", 2))
        source = _source_priority(meta)

        final_score = (
            w_semantic * semantic +
            w_authority * authority +
            w_source * source
        )

        combined[i] = final_score

    # -----------------------------------------------------
    # Rank and return top-k
    # -----------------------------------------------------
    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    top_indices = [idx for idx, _ in ranked[:final_top_k]]

    results = []
    for i in top_indices:
        ch = chunks[i]
        results.append(
            {
                "text": ch["text"],
                "file": ch.get("file", "unknown"),
                "index": i,
                "score": combined[i],
                "authority": ch.get("authority", 2),
                "metadata": ch.get("metadata", {}),
            }
        )

    return results
