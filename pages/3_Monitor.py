import os
import streamlit as st
import chromadb

st.title("📊 Monitoring Dashboard")

client = chromadb.PersistentClient(path="data/chroma_db")
collection = client.get_or_create_collection("rag_docs")

st.metric("Indexed Documents", collection.count())

st.subheader("Transcript Counts")
st.write("PDF:", len(os.listdir("data/transcripts_pdf")))
st.write("Audio:", len(os.listdir("data/transcripts_audio")))
