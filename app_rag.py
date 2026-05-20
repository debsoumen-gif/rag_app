# app_rag.py — FAISS + BM25 Hybrid RAG
# Updated: 2026-05-18 17:25 (Paramus, NJ)

from rag_search import search_hybrid
from llm_client import ask_llm

def build_context(chunks):
    return "\n\n".join([c["text"] for c in chunks])

def answer_question(query: str, top_k: int = 8):
    chunks = search_hybrid(query, final_top_k=top_k)
    if not chunks:
        return "No results found in index.", []

    context = build_context(chunks)
    answer = ask_llm(query, context)

    return answer, chunks
