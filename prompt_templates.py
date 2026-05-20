# prompt_templates.py — Compact prompt for small models

def build_compact_prompt(question: str, context: str) -> str:
    return f"""
Use ONLY the context below to answer the question briefly.

Question:
{question}

Context:
{context}

Answer in 5–10 short bullet points.
"""
