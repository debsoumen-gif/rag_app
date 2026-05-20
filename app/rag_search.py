from pathlib import Path
from typing import List, Dict, Any
import numpy as np

from vectorstore_faiss import load_faiss
from local_embeddings import get_local_embedding
from reranker import rerank
from bm25_search import search_bm25

BASE = Path(__file__).resolve().parent
MAX_CONTEXT_CHARS = 6000

def search_hybrid(query: str,
                  faiss_top_k: int = 50,
                  bm25_top_k: int = 50,
                  final_top_k: int = 5,
                  w_semantic: float = 0.7,
                  w_keyword: float = 0.3) -> List[Dict[str, Any]]:

    index, metadata = load_faiss()

    # FAISS semantic search
    q_emb = get_local_embedding(query)
    q_vec = np.array([q_emb], dtype="float32")
    distances, indices = index.search(q_vec, faiss_top_k)
    faiss_idxs = [i for i in indices[0] if i >= 0]

    faiss_scores = {}
    if faiss_idxs:
        # Convert distances to similarity (optional but nicer)
        max_dist = max(distances[0])
        min_dist = min(distances[0])
        span = max_dist - min_dist if max_dist != min_dist else 1.0
        for rank, idx in enumerate(faiss_idxs):
            dist = distances[0][rank]
            sim = 1.0 - (dist - min_dist) / span
            faiss_scores[idx] = sim

    # BM25 keyword search
    bm25_results = search_bm25(query, k=bm25_top_k)
    bm25_scores = {}
    if bm25_results:
        max_bm25 = max(r["score"] for r in bm25_results) or 1.0
        for r in bm25_results:
            bm25_scores[r["idx"]] = r["score"] / max_bm25

    # Merge indices
    all_indices = set(faiss_scores.keys()) | set(bm25_scores.keys())

    candidates = []
    for idx in all_indices:
        sem = faiss_scores.get(idx, 0.0)
        key = bm25_scores.get(idx, 0.0)
        hybrid = w_semantic * sem + w_keyword * key

        meta = metadata[idx]
        candidates.append(
            {
                "id": idx,
                "hybrid_score": float(hybrid),
                "semantic_score": float(sem),
                "keyword_score": float(key),
                "file": meta["file"],
                "chunk_index": meta["chunk_index"],
                "text": meta["text"],
            }
        )

    # Sort by hybrid score
    candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
    top_candidates = candidates[:max(final_top_k * 5, final_top_k)]

    # Rerank with cross-encoder
    texts = [c["text"] for c in top_candidates]
    reranked = rerank(query, texts, top_k=final_top_k)

    results = []
    for orig_idx, rerank_score in reranked:
        item = top_candidates[orig_idx]
        item["rerank_score"] = float(rerank_score)
        results.append(item)

    return results

def build_context(chunks: List[Dict[str, Any]], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    context_parts = []
    total = 0
    for c in chunks:
        t = c["text"].strip()
        if not t:
            continue
        if total + len(t) > max_chars:
            break
        context_parts.append(t)
        total += len(t)
    return "\n\n".join(context_parts)
