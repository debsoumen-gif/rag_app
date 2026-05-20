"""
NOTE:
Edge sometimes injects `edge_all_open_tabs` when copying from chat.
That metadata is NOT part of this file. Do NOT paste it here.
"""

from pathlib import Path
import json
from semantic_chunker import semantic_chunks
from local_embeddings import get_local_embedding

BASE = Path(__file__).resolve().parent
AUDIO_TXT_DIR = BASE / "data" / "transcripts_text"
PDF_TXT_DIR = BASE / "data" / "pdf_text"
OUT = BASE / "data" / "embedding_checkpoint.jsonl"

def process_one(txt_path: Path):
    text = txt_path.read_text(encoding="utf-8")
    chunks = semantic_chunks(text)

    records = []
    for idx, chunk in enumerate(chunks):
        emb = get_local_embedding(chunk)
        rec = {
            "id": f"{txt_path.stem}::chunk{idx}",
            "text": chunk,
            "embedding": emb,
        }
        records.append(rec)
    return records

def main():
    txt_files = sorted(AUDIO_TXT_DIR.glob("*.txt")) + sorted(PDF_TXT_DIR.glob("*.txt"))
    if not txt_files:
        print("No TXT files found.")
        return

    with OUT.open("w", encoding="utf-8") as f:
        for txt in txt_files:
            records = process_one(txt)
            for r in records:
                f.write(json.dumps(r) + "\n")
            print(f"Processed {txt.name} chunks: {len(records)}")

    print("Done. embedding_checkpoint.jsonl created.")

if __name__ == "__main__":
    main()
