from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent


def run_audio_ingest():
    subprocess.run(["python", "transcribe_mp3s.py"], cwd=BASE)


def run_pdf_ingest():
    subprocess.run(["python", "extract_pdfs_advanced.py"], cwd=BASE)


def run_index_build():
    subprocess.run(["python", "build_index.py"], cwd=BASE)
