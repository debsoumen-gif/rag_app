import sys
import os

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import faiss
import numpy as np

from split_tiers import tier1_chunks, tier2_chunks

# Import the SentenceTransformer model
from embed import _model as model

def embed(texts):
    return np.array([model.encode(t) for t in texts]).astype("float32")

# -------------------------
# Build Tier 1 FAISS index
# -------------------------
tier1_texts = [t for t, s in tier1_chunks]
tier1_embeddings = embed(tier1_texts)

dim = tier1_embeddings.shape[1]
index_tier1 = faiss.IndexFlatL2(dim)
index_tier1.add(tier1_embeddings)
faiss.write_index(index_tier1, "faiss_tier1_mp3.index")

# -------------------------
# Build Tier 2+ FAISS index
# -------------------------
tier2_texts = [t for t, s in tier2_chunks]
tier2_embeddings = embed(tier2_texts)

index_tier2 = faiss.IndexFlatL2(dim)
index_tier2.add(tier2_embeddings)
faiss.write_index(index_tier2, "faiss_tier2_scriptures.index")

print("Indexes built successfully.")
