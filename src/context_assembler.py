import re

def clean_text(text: str) -> str:
    text = text.replace("\n", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def dedupe_chunks(chunks):
    seen = set()
    unique = []
    for c in chunks:
        t = c["text"]
        if t not in seen:
            seen.add(t)
            unique.append(c)
    return unique

def assemble_context(results, max_tokens=1500):
    results = sorted(results, key=lambda x: x["score"])
    results = dedupe_chunks(results)

    cleaned = []
    for r in results:
        cleaned.append({
            "text": clean_text(r["text"]),
            "source": r["source"],
            "uid": r["uid"],
            "score": r["score"]
        })

    final_context = []
    token_count = 0

    for r in cleaned:
        tokens = len(r["text"].split())
        if token_count + tokens > max_tokens:
            break
        final_context.append(r)
        token_count += tokens

    context_str = "\n\n".join(
        f"[{c['source']} | {c['uid']}]\n{c['text']}"
        for c in final_context
    )

    return context_str
