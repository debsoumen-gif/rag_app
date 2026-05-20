import os
import json
from tqdm import tqdm
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


DATA_DIR = "data/transcripts_json"
OUTPUT_DIR = "data"


# ---------------------------------------------------------
# Load all JSON transcript files
# ---------------------------------------------------------

def load_json_files():
    files = []
    for fname in os.listdir(DATA_DIR):
        if fname.endswith(".json"):
            path = os.path.join(DATA_DIR, fname)
            with open(path, "r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                    files.append((fname, data))
                except:
                    pass
    return files


# ---------------------------------------------------------
# Build documents + metadata (supports dict + string entries)
# ---------------------------------------------------------

def build_documents(json_files):
    docs = []
    metadata = []

    for fname, data in json_files:
        for entry in data:

            # Case 1: entry is a plain string
            if isinstance(entry, str):
                text = entry.strip()
                if not text:
                    continue

                uid = f"{fname}_{len(metadata)}"

                docs.append(text)
                metadata.append({
                    "uid": uid,
                    "source": fname,
                    "text": text
                })
                continue

            # Case 2: entry is a dictionary
            if isinstance(entry, dict):
                text = entry.get("text", "").strip()
                if not text:
                    continue

                uid = entry.get("uid", f"{fname}_{len(metadata)}")

                docs.append(text)
                metadata.append({
                    "uid": uid,
                    "source": fname,
                    "text": text
                })
                continue

            # Case 3: unsupported type → skip
            continue

    return docs, metadata


# ---------------------------------------------------------
# Save metadata.json
# ---------------------------------------------------------

def save_metadata(metadata):
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------
# Build FAISS index using LangChain
# ---------------------------------------------------------

def build_faiss_index():
    print("Loading JSON files...")
    json_files = load_json_files()

    print("Building documents...")
    docs, metadata = build_documents(json_files)

    print("Saving metadata...")
    save_metadata(metadata)

    print("Embedding documents...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Building FAISS index...")
    vectorstore = FAISS.from_texts(
        texts=docs,
        embedding=embeddings,
        metadatas=metadata
    )

    print("Saving FAISS index...")
    vectorstore.save_local(
        folder_path=OUTPUT_DIR,
        index_name="faiss"
    )

    print("FAISS index built successfully.")


# ---------------------------------------------------------
# Run script
# ---------------------------------------------------------

if __name__ == "__main__":
    build_faiss_index()
