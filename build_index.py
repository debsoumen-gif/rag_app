import os
import json
import chromadb
from sentence_transformers import SentenceTransformer

import numpy as np
import openai




TRANSCRIPTS_PDF_DIR = "data/transcripts_pdf"
TRANSCRIPTS_AUDIO_DIR = "data/transcripts_audio"
DB_DIR = "data/chroma_db"

client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_or_create_collection("rag_docs")
model = SentenceTransformer("all-MiniLM-L6-v2")


def sanitize_metadata(meta):
    safe = {}
    for k, v in meta.items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            safe[k] = v
        else:
            safe[k] = str(v)
    return safe


def load_pdf_docs():
    docs, metadatas, ids = [], [], []
    if not os.path.exists(TRANSCRIPTS_PDF_DIR):
        return docs, metadatas, ids

    for fname in os.listdir(TRANSCRIPTS_PDF_DIR):
        if not fname.endswith(".json"):
            continue

        path = os.path.join(TRANSCRIPTS_PDF_DIR, fname)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        file_name = data.get("file", fname)
        metadata = sanitize_metadata(data.get("metadata", {}))

        for page in data.get("pages", []):
            text = (page.get("text") or "").strip()
            if not text:
                continue

            page_num = page.get("page_number")
            chunk_idx = page.get("chunk_index")

            doc_id = f"pdf::{file_name}::p{page_num}::c{chunk_idx}"

            meta = sanitize_metadata(
                {
                    "source": "pdf",
                    "file": file_name,
                    "page": page_num,
                    "chunk_index": chunk_idx,
                    "thumbnail": metadata.get("thumbnail"),
                    "title": metadata.get("title"),
                    "author": metadata.get("author"),
                }
            )

            docs.append(text)
            metadatas.append(meta)
            ids.append(doc_id)

    return docs, metadatas, ids


def load_audio_docs():
    docs, metadatas, ids = [], [], []
    if not os.path.exists(TRANSCRIPTS_AUDIO_DIR):
        return docs, metadatas, ids

    for fname in os.listdir(TRANSCRIPTS_AUDIO_DIR):
        if not fname.endswith(".json"):
            continue

        path = os.path.join(TRANSCRIPTS_AUDIO_DIR, fname)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        file_name = data.get("file", fname)

        for seg in data.get("segments", []):
            text = (seg.get("text") or "").strip()
            if not text:
                continue

            start = seg.get("start")
            end = seg.get("end")
            seg_id = seg.get("uid") or f"{start}_{end}"

            doc_id = f"audio::{file_name}::{seg_id}"

            meta = sanitize_metadata(
                {
                    "source": "audio",
                    "file": file_name,
                    "start": start,
                    "end": end,
                }
            )

            docs.append(text)
            metadatas.append(meta)
            ids.append(doc_id)

    return docs, metadatas, ids


def batch_add(collection, docs, metadatas, ids, embeddings, batch_size=5000):
    total = len(docs)
    print(f"[INFO] Adding {total} documents in batches of {batch_size}...")
    for i in range(0, total, batch_size):
        end = min(i + batch_size, total)
        print(f"[INFO] Adding batch {i} → {end}")
        collection.add(
            documents=docs[i:end],
            metadatas=metadatas[i:end],
            ids=ids[i:end],
            embeddings=embeddings[i:end],
        )


if __name__ == "__main__":
    pdf_docs, pdf_meta, pdf_ids = load_pdf_docs()
    audio_docs, audio_meta, audio_ids = load_audio_docs()

    docs = pdf_docs + audio_docs
    metadatas = pdf_meta + audio_meta
    ids = pdf_ids + audio_ids

    if not docs:
        print("No documents to index.")
        raise SystemExit

    unique_docs = []
    unique_meta = []
    unique_ids = []
    seen = set()

    for d, m, i in zip(docs, metadatas, ids):
        if i not in seen:
            seen.add(i)
            unique_docs.append(d)
            unique_meta.append(m)
            unique_ids.append(i)

    docs = unique_docs
    metadatas = unique_meta
    ids = unique_ids

    embeddings = model.encode(docs).tolist()

    try:
        collection.delete()
    except Exception:
        pass

    batch_add(collection, docs, metadatas, ids, embeddings)

    print(f"Indexed {len(docs)} documents successfully.")
