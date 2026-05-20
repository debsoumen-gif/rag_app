# reranker.py
from sentence_transformers import CrossEncoder

# stronger than the L-6 model
model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2")

def rerank(query: str, texts: list, top_k: int = 5):
    pairs = [[query, t] for t in texts]
    scores = model.predict(pairs)

    ranked = sorted(
        enumerate(scores),
        key=lambda x: x[1],
        reverse=True
    )
    return ranked[:top_k]
