# rag_quality_tools/speaker_chunker.py
import json
from pathlib import Path
from text_cleaning import clean_text_basic

def build_speaker_chunks(json_path: Path, source_name: str, max_tokens=420, overlap=120):
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = []
    buffer_tokens = []
    buffer_meta = {"speaker": None, "start": None, "end": None}

    def flush():
        nonlocal buffer_tokens, buffer_meta, chunks
        if not buffer_tokens:
            return
        text = " ".join(buffer_tokens).strip()
        chunks.append(
            {
                "text": text,
                "file": source_name,
                "index": len(chunks),
                "authority": 2,
                "metadata": {
                    "type": "lecture",
                    "speaker": buffer_meta["speaker"],
                    "start": buffer_meta["start"],
                    "end": buffer_meta["end"],
                },
            }
        )

    for seg in data:
        speaker = seg.get("speaker", "unknown")
        start = seg.get("start")
        end = seg.get("end")
        cleaned = clean_text_basic(seg.get("text", ""))

        if not cleaned:
            continue

        if buffer_meta["speaker"] and speaker != buffer_meta["speaker"]:
            flush()
            buffer_tokens = []

        buffer_meta["speaker"] = speaker
        if buffer_meta["start"] is None:
            buffer_meta["start"] = start
        buffer_meta["end"] = end

        for tok in cleaned.split():
            buffer_tokens.append(tok)
            if len(buffer_tokens) >= max_tokens:
                flush()
                buffer_tokens = buffer_tokens[-overlap:]
                buffer_meta["start"] = start

    flush()
    return chunks
