import json
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from context_assembler import assemble_context



# ---------------------------------------------------------
# Load FAISS index + metadata
# ---------------------------------------------------------

def load_faiss_index(
    index_path="data/faiss.index",
    metadata_path="data/metadata.json"
):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    index = FAISS.load_local(
        folder_path="data",
        embeddings=embeddings,
        index_name="faiss",
        allow_dangerous_deserialization=True
    )

    return index, metadata, embeddings


# ---------------------------------------------------------
# BM25 keyword search
# ---------------------------------------------------------

def build_bm25(metadata):
    corpus = [m["text"] for m in metadata]
    tokenized = [doc.split() for doc in corpus]
    return BM25Okapi(tokenized)


# ---------------------------------------------------------
# Hybrid search (FAISS + BM25)
# ---------------------------------------------------------

def hybrid_search(query, faiss_index, bm25, metadata, embeddings, top_k=20):
    # FAISS vector search
    #faiss_docs = faiss_index.similarity_search(query, k=top_k)
    #faiss_scores = {d.metadata["uid"]: d.metadata["score"] for d in faiss_docs}
    faiss_docs = faiss_index.similarity_search_with_score(query, k=top_k)
    faiss_scores = {doc.metadata["uid"]: float(score) for doc, score in faiss_docs}

    # BM25 keyword search
    tokenized_query = query.split()
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_top = np.argsort(bm25_scores)[::-1][:top_k]

    bm25_results = {}
    for idx in bm25_top:
        uid = metadata[idx]["uid"]
        bm25_results[uid] = float(bm25_scores[idx])

    # Score fusion
    fused = {}
    for uid in set(list(faiss_scores.keys()) + list(bm25_results.keys())):
        v = faiss_scores.get(uid, 0.0)
        k = bm25_results.get(uid, 0.0)
        fused[uid] = (0.6 * v) + (0.4 * k)

    # Sort by fused score
    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    top_uids = [uid for uid, _ in ranked[:top_k]]

    # Return metadata entries
    return [m for m in metadata if m["uid"] in top_uids]


# ---------------------------------------------------------
# Reranking with CrossEncoder
# ---------------------------------------------------------

def rerank(query, candidates, top_k=10):
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    pairs = [(query, c["text"]) for c in candidates]
    scores = model.predict(pairs)

    for i, s in enumerate(scores):
        candidates[i]["rerank_score"] = float(s)

    ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]


# ---------------------------------------------------------
# Final retrieval pipeline
# ---------------------------------------------------------

def retrieve(query, top_k=10):
    faiss_index, metadata, embeddings = load_faiss_index()
    bm25 = build_bm25(metadata)

    hybrid_candidates = hybrid_search(
        query=query,
        faiss_index=faiss_index,
        bm25=bm25,
        metadata=metadata,
        embeddings=embeddings,
        top_k=50
    )

    reranked = rerank(query, hybrid_candidates, top_k=top_k)

    # Convert to context assembly format
    formatted = []
    for r in reranked:
        formatted.append({
            "text": r["text"],
            "source": r["source"],
            "uid": r["uid"],
            "score": r["rerank_score"]
        })

    context = assemble_context(formatted)
    return context, reranked


# ---------------------------------------------------------
# Example usage
# ---------------------------------------------------------

if __name__ == "__main__":
    q = "What does Bhagavad Gita say about the nature of the soul?"
    context, results = retrieve(q, top_k=5)

    print("\n=== CONTEXT ===\n")
    print(context)

    print("\n=== TOP RESULTS ===")
    for r in results:
        print("\n---")
        print("UID:", r["uid"])
        print("Source:", r["source"])
        print("Text:", r["text"][:300], "...")
