import os
import subprocess

PDF_DIR = "data/pdf"
AUDIO_DIR = "data/audio"

os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)


def save_uploaded_file(uploaded_file, folder):
    path = os.path.join(folder, uploaded_file.name)
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path


def ingest_pdf(path):
    subprocess.run(["python", "extract_pdfs.py"])
    subprocess.run(["python", "build_index.py"])


def ingest_audio(path):
    subprocess.run(["python", "transcribe_mp3s.py"])
    subprocess.run(["python", "build_index.py"])
