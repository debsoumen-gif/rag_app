# rag_quality_tools/rerank_priority.py
def source_priority(meta: dict) -> float:
    t = meta.get("type", "").lower()
    if t == "shastra":
        return 1.0
    if t == "lecture":
        return 0.7
    return 0.4
