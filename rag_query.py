import sys
import os

# Ensure project root and scripts folder are importable
sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), "scripts"))

from scripts.router import retrieve_with_router
from llm_client import call_llm_with_retry


def build_prompt(query, retrieved_chunks):
    """
    Build the final prompt for the LLM using retrieved context.
    """
    context = "\n\n".join(
        f"[Source: {c['source']} | Tier {c['tier']} | Distance {c['distance']:.4f}]\n{c['text']}"
        for c in retrieved_chunks
    )

    prompt = f"""
You are a Hindu scripture assistant. Use ONLY the context below to answer.

### CONTEXT ###
{context}

### QUESTION ###
{query}

### INSTRUCTIONS ###
- If Tier 1 (MP3 transcripts) was used, prioritize that voice.
- If Tier 2 (scriptures) was used, answer strictly from scripture.
- Do NOT hallucinate.
- If the answer is not in the context, say "The scriptures do not mention this directly."

### ANSWER ###
"""
    return prompt.strip()


def ask(query):
    print(f"\n=== QUERY: {query} ===\n")

    # Retrieve chunks using your multi-tier router
    retrieved = retrieve_with_router(query, k=5, threshold=0.35, debug=True)

    # Build prompt for LLM
    prompt = build_prompt(query, retrieved)

    # Generate answer using Ollama
    answer = call_llm_with_retry(prompt)

    print("\n=== ANSWER ===\n")
    print(answer)
    return answer


if __name__ == "__main__":
    while True:
        query = input("\nAsk a question (or type 'exit'): ")
        if query.lower() == "exit":
            break
        ask(query)
