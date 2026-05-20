import os
import json
import chromadb
import streamlit as st

TRANSCRIPTS_PDF_DIR = "data/transcripts_pdf"
TRANSCRIPTS_AUDIO_DIR = "data/transcripts_audio"
DB_DIR = "data/chroma_db"

client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_or_create_collection("rag_docs")

st.set_page_config(page_title="RAG Monitor", layout="wide")
st.title("📊 RAG Monitoring Dashboard")

pdf_files = [f for f in os.listdir(TRANSCRIPTS_PDF_DIR) if f.endswith(".json")] if os.path.exists(TRANSCRIPTS_PDF_DIR) else []
audio_files = [f for f in os.listdir(TRANSCRIPTS_AUDIO_DIR) if f.endswith(".json")] if os.path.exists(TRANSCRIPTS_AUDIO_DIR) else []

st.subheader("Ingestion Status")
col1, col2 = st.columns(2)
with col1:
    st.metric("PDF transcripts", len(pdf_files))
with col2:
    st.metric("Audio transcripts", len(audio_files))

st.subheader("Index Stats")
try:
    count = collection.count()
    st.metric("Indexed documents", count)
except Exception as e:
    st.error(f"Error reading index: {e}")

st.subheader("Recent PDF transcripts")
for f in pdf_files[:10]:
    st.write(f"- {f}")

st.subheader("Recent Audio transcripts")
for f in audio_files[:10]:
    st.write(f"- {f}")
