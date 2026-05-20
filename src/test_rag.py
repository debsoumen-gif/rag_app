from src.rag import RAG

rag = RAG()

question = "who am I according to gita?"
answer, chunks = rag.query(question)

print("\n=== ANSWER ===\n")
print(answer)

print("\n=== SOURCES USED ===\n")
for c in chunks:
    print(f"- {c.teacher} | {c.work} | {c.location}")
