import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

DB_DIR = "data/chroma_db"
client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_or_create_collection("rag_docs")

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
llm_client = OpenAI()


def embed(text):
    return embed_model.encode([text]).tolist()[0]


def retrieve(query, k=8, source_filter=None, file_filter=None):
    q_emb = embed(query)
    res = collection.query(query_embeddings=[q_emb], n_results=k)

    docs = res["documents"][0]
    metas = res["metadatas"][0]
    ids = res["ids"][0]

    results = list(zip(docs, metas, ids))

    if source_filter:
        results = [r for r in results if r[1]["source"] in source_filter]

    if file_filter:
        results = [r for r in results if r[1]["file"] in file_filter]

    return results


def ask_llm(query, context):
    prompt = f"""
Answer using ONLY the context below.

CONTEXT:
{context}

QUESTION:
{query}
"""
    resp = llm_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()
