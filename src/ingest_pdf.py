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

    # PDF text tends to be longer, so adjust thresholds
    if length < 30:
        base = 0.4
    elif length < 120:
        base = 0.7
    else:
        base = 0.9

    penalty = min(0.5, weird_ratio * 4.0)
    return max(0.1, base - penalty)

def ingest_pdf_json(path: str, work: str, teacher: str = "unknown") -> List[DocChunk]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    file_name = os.path.basename(data.get("file", path))
    chunks: List[DocChunk] = []

    for page in data.get("pages", []):
        text = (page.get("text") or "").strip()
        if not text:
            continue

        page_num = page.get("page_number", 0)
        uid = page.get("uid") or f"{file_name}_page_{page_num}"

        quality = estimate_quality(text)

        chunk = DocChunk(
            id=uid,
            text=text,
            source_type="pdf",
            teacher=teacher,
            work=work,
            location=f"page {page_num}",
            quality_score=quality,
            extra={"file": file_name}
        )
        chunks.append(chunk)

    return chunks
