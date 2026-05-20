from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

index = FAISS.load_local(
    folder_path="data",
    embeddings=emb,
    index_name="faiss",
    allow_dangerous_deserialization=True
)

print("Number of vectors:", index.index.ntotal)
