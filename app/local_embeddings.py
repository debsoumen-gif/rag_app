
from sentence_transformers import SentenceTransformer

# gte-large: strong semantic model, great for RAG
MODEL_NAME = "thenlper/gte-large"

_model = None

def get_local_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

def get_local_embedding(text: str):
    model = get_local_model()
    # sentence-transformers handles batching internally if needed
    emb = model.encode(text.replace("\n", " "), show_progress_bar=False)
    return emb.tolist()
