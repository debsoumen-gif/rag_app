# embed.py — compact embedding wrapper matching your stored embeddings

from sentence_transformers import SentenceTransformer

# IMPORTANT: must match the model used to create embedding_checkpoint.jsonl
_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed_text(text: str):
    """
    Returns a float32 numpy array embedding.
    Compact and CPU-friendly.
    """
    emb = _model.encode(text, normalize_embeddings=True)
    return emb.astype("float32")
