from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent

def run(script_name: str):
    print(f"\n=== Running {script_name} ===")
    subprocess.run(["python", script_name], cwd=BASE, check=True)

def main():
    print("=== LOCAL INGESTION START ===")

    # You already have TXT files, so we start from TXT → embeddings
    run("ingest_txt_to_embeddings.py")
    run("build_faiss_index.py")
    run("bm25_index_builder.py")

    print("\n=== LOCAL INGESTION COMPLETE ===")

if __name__ == "__main__":
    main()
