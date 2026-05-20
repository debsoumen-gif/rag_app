import json
import os
import re
from typing import List
from .schema import DocChunk

WEIRD_CHAR_PATTERN = re.compile(r"[\u0000-\u001F\u007F]")

def estimate_quality(text: str) -> float:
    text = text.strip()
    if not text:
        return 0.0
    length = len(text)
    weird = len(WEIRD_CHAR_PATTERN.findall(text))
    weird_ratio = weird / max(length, 1)

    # basic rules
    if length < 20:
        base = 0.3
    elif length < 60:
        base = 0.6
    else:
        base = 0.8

    penalty = min(0.5, weird_ratio * 5.0)
    return max(0.1, base - penalty)

def ingest_mp3_json(path: str, teacher: str, work: str) -> List[DocChunk]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    file_name = os.path.basename(data.get("file", path))
    chunks: List[DocChunk] = []

    for seg in data.get("segments", []):
        text = (seg.get("text") or "").strip()
        if not text:
            continue

        start = seg.get("start", 0.0)
        end = seg.get("end", 0.0)
        uid = seg.get("uid") or f"{file_name}_{start}_{end}"

        quality = estimate_quality(text)

        chunk = DocChunk(
            id=uid,
            text=text,
            source_type="mp3",
            teacher=teacher,
            work=work,
            location=f"{start:.1f}-{end:.1f}s",
            quality_score=quality,
            extra={"file": file_name}
        )
        chunks.append(chunk)

    return chunks
