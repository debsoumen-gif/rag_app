from src.retriever import Retriever
from src.generator import Generator

class RAG:
    def __init__(self):
        self.retriever = Retriever()
        self.generator = Generator()

    def query(self, question: str):
        chunks = self.retriever.search(question)
        answer = self.generator.answer(question, chunks)
        return answer, chunks
