# query_rewrite.py — Domain-Aware Rewriting

from openai import OpenAI
client = OpenAI()

def rewrite_query(original: str) -> str:
    prompt = f"""
Rewrite the following user question into a focused search query.
If the question mentions a scripture (Gita, Purana, Upanishad, Bhagavatam),
preserve that scripture name in the rewritten query.
Do NOT answer the question.

Question:
{original}
"""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()
