import os
import json
import streamlit as st

st.title("📚 Sources")

PDF_DIR = "data/transcripts_pdf"
AUDIO_DIR = "data/transcripts_audio"

pdfs = os.listdir(PDF_DIR)
audios = os.listdir(AUDIO_DIR)

st.subheader("PDFs")
for f in pdfs:
    st.write(f"- {f}")

st.subheader("Audio Transcripts")
for f in audios:
    st.write(f"- {f}")
