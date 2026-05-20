# ask.py

from fastapi import APIRouter
from pydantic import BaseModel

from rag_search import search_hybrid, build_context
from prompt_templates import (
    select_template_mode,
    build_answer_prompt,
)

from llm_client import call_llm  # your LLM wrapper

router = APIRouter()

class AskRequest(BaseModel):
    question: str
    style: str = "devotional"   # optional
    top_k: int = 5              # optional


@router.post("/ask")
async def ask_question(payload: AskRequest):
    question = payload.question

    # 1. Hybrid retrieval
    retrieved = search_hybrid(question, final_top_k=payload.top_k)
    context = build_context(retrieved)

    # 2. Template selection
    mode, count = select_template_mode(question)

    # 3. Build prompt
    prompt = build_answer_prompt(
        question=question,
        context=context,
        mode=mode,
        style=payload.style,
        count=count,
    )

    # 4. Call LLM
    answer = call_llm(prompt)

    return {
        "question": question,
        "mode": mode,
        "count": count,
        "answer": answer,
        "chunks_used": len(retrieved),
    }
