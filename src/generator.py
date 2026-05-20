

import os
import textwrap
from typing import List
from src.schema import DocChunk
from openai import OpenAI

# You can swap this for any LLM provider later
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


SYSTEM_PROMPT = """
You are a multi-source spiritual assistant.
You answer questions using ONLY the provided context.
If the sources disagree, explain the differences.
Always cite teacher, work, and location.

Format:
1. Direct answer
2. Supporting quotes (short)
3. Citations list
"""

def build_context(chunks: List[DocChunk]) -> str:
    parts = []
    for c in chunks:
        parts.append(
            f"[{c.teacher} | {c.work} | {c.location}]\n{c.text}"
        )
    return "\n\n".join(parts)

class Generator:
    def __init__(self, model="gpt-4o-mini"):
        self.model = model

    def answer(self, query: str, chunks: List[DocChunk]) -> str:
        context = build_context(chunks)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {query}\n\nContext:\n{context}"}
        ]

        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
        )

        return response.choices[0].message.content
