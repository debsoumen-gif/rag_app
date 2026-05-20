import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import faiss
import numpy as np

from scripts.split_tiers import tier1_chunks, tier2_chunks

from embed import _model as model  # SentenceTransformer

# ---------- Load FAISS indexes ----------

TIER1_INDEX_PATH = "faiss_tier1_mp3.index"
TIER2_INDEX_PATH = "faiss_tier2_scriptures.index"

index_tier1 = faiss.read_index(TIER1_INDEX_PATH)
index_tier2 = faiss.read_index(TIER2_INDEX_PATH)

# Keep texts/sources in memory for reconstruction
tier1_texts = [t for t, s in tier1_chunks]
tier1_sources = [s for t, s in tier1_chunks]

tier2_texts = [t for t, s in tier2_chunks]
tier2_sources = [s for t, s in tier2_chunks]


def embed(texts):
    return np.array([model.encode(t) for t in texts]).astype("float32")


def retrieve_with_router(query, k=5, threshold=0.35, debug=True):
    q_emb = embed([query])

    # ----- Tier 1: MP3 transcripts -----
    D1, I1 = index_tier1.search(q_emb, k)
    best_tier1 = float(D1[0][0])

    if debug:
        print(f"[Router] Tier 1 best distance: {best_tier1:.4f}")

    if best_tier1 < threshold:
        if debug:
            print("[Router] Using TIER 1 (MP3 transcripts)")
        results = []
        for rank, idx in enumerate(I1[0]):
            text = tier1_texts[idx]
            source = tier1_sources[idx]
            dist = float(D1[0][rank])
            results.append({"text": text, "source": source, "distance": dist, "tier": 1})
        return results

    # ----- Tier 2: Scriptures (Gita, SB, CC, Ramayan, Mahabharat, etc.) -----
    D2, I2 = index_tier2.search(q_emb, k)
    best_tier2 = float(D2[0][0])

    if debug:
        print(f"[Router] Tier 2 best distance: {best_tier2:.4f}")
        print("[Router] Using TIER 2 (Scriptures)")

    results = []
    for rank, idx in enumerate(I2[0]):
        text = tier2_texts[idx]
        source = tier2_sources[idx]
        dist = float(D2[0][rank])
        results.append({"text": text, "source": source, "distance": dist, "tier": 2})
    return results
