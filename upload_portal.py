import os
import subprocess
import streamlit as st

PDF_DIR = "data/pdf"
AUDIO_DIR = "data/audio"

os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)

st.set_page_config(page_title="RAG Ingestion Portal", layout="wide")
st.title("RAG Ingestion Portal")

tab_pdf, tab_audio = st.tabs(["📄 PDFs", "🎧 MP3s"])

with tab_pdf:
    st.subheader("Upload PDFs")
    uploaded_pdfs = st.file_uploader(
        "Select PDF files", type=["pdf"], accept_multiple_files=True
    )

    if uploaded_pdfs:
        for f in uploaded_pdfs:
            path = os.path.join(PDF_DIR, f.name)
            with open(path, "wb") as out:
                out.write(f.read())
        st.success(f"Saved {len(uploaded_pdfs)} PDF(s) to {PDF_DIR}")

    if st.button("Process PDFs"):
        with st.spinner("Extracting PDFs and rebuilding index..."):
            subprocess.run(["python", "extract_pdfs.py"])
        st.success("PDFs processed and index rebuilt.")

with tab_audio:
    st.subheader("Upload MP3s")
    uploaded_mp3s = st.file_uploader(
        "Select MP3 files", type=["mp3"], accept_multiple_files=True
    )

    if uploaded_mp3s:
        for f in uploaded_mp3s:
            path = os.path.join(AUDIO_DIR, f.name)
            with open(path, "wb") as out:
                out.write(f.read())
        st.success(f"Saved {len(uploaded_mp3s)} MP3(s) to {AUDIO_DIR}")

    if st.button("Transcribe MP3s"):
        with st.spinner("Transcribing MP3s and rebuilding index..."):
            subprocess.run(["python", "transcribe_mp3s.py"])
        st.success("MP3s transcribed and index rebuilt.")
