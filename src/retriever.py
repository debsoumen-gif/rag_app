import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

from src.schema import DocChunk

# -----------------------------
# CONFIG
# -----------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

INDEX_PATH = "vector_store/faiss.index"
META_PATH = "vector_store/metadata.pkl"

TOP_K = 40          # over-retrieve
FINAL_K = 8         # final reranked chunks
QUALITY_THRESHOLD = 0.5


class Retriever:
    def __init__(self):
        print("Loading embedding model...")
        self.embedder = SentenceTransformer(EMBED_MODEL)

        print("Loading reranker...")
        self.reranker = CrossEncoder(RERANK_MODEL)

        print("Loading FAISS index...")
        self.index = faiss.read_index(INDEX_PATH)

        print("Loading metadata...")
        with open(META_PATH, "rb") as f:
            self.metadata = pickle.load(f)

    def embed_query(self, query: str):
        return self.embedder.encode([query])[0]

    def search(self, query: str):
        q_emb = self.embed_query(query).astype("float32")

        # -----------------------------
        # 1. Over-retrieve from FAISS
        # -----------------------------
        distances, indices = self.index.search(np.array([q_emb]), TOP_K)
        indices = indices[0]

        candidates = [self.metadata[i] for i in indices]

        # -----------------------------
        # 2. Filter by quality_score
        # -----------------------------
        candidates = [c for c in candidates if c.quality_score >= QUALITY_THRESHOLD]

        if not candidates:
            return []

        # -----------------------------
        # 3. Rerank using cross-encoder
        # -----------------------------
        pairs = [[query, c.text] for c in candidates]
        scores = self.reranker.predict(pairs)

        for c, s in zip(candidates, scores):
            c.score = float(s)

        # Sort by reranker score
        candidates.sort(key=lambda x: x.score, reverse=True)

        # -----------------------------
        # 4. Return top N
        # -----------------------------
        return candidates[:FINAL_K]
