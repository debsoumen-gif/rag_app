from dataclasses import dataclass
from typing import Literal, Dict, Any

SourceType = Literal["mp3", "pdf", "note", "web", "other"]

@dataclass
class DocChunk:
    id: str
    text: str
    source_type: SourceType          # "mp3", "pdf", ...
    teacher: str                     # "Prabhupada", "Radhanath Swami", ...
    work: str                        # "Bhagavad-gita", "SB 8.1", ...
    location: str                    # "BG 2.13", "p.12", "00:35–00:40", ...
    quality_score: float             # 0.0–1.0 (how trustworthy / clean)
    extra: Dict[str, Any]            # file name, date, tags, etc.
    score: float = 0.0               # reranker score (added at retrieval time)
