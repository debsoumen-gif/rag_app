from fastapi import FastAPI
from pydantic import BaseModel
from src.rag import RAG

app = FastAPI()
rag = RAG()

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    sources: list

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    answer, chunks = rag.query(req.question)

    sources = [
        {
            "teacher": c.teacher,
            "work": c.work,
            "location": c.location,
            "quality_score": c.quality_score,
            "rerank_score": c.score,
        }
        for c in chunks
    ]

    return QueryResponse(answer=answer, sources=sources)
