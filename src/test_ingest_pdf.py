from pathlib import Path
from .ingest_pdf import ingest_pdf_json

def main():
    path = Path("data/pdf_json/Ramayan.json")  # change to a real file
    chunks = ingest_pdf_json(str(path), work="Ramayana", teacher="Valmiki")

    print(f"Loaded {len(chunks)} PDF chunks")
    for c in chunks[:5]:
        print("----")
        print("ID:", c.id)
        print("Source:", c.source_type)
        print("Teacher:", c.teacher)
        print("Work:", c.work)
        print("Location:", c.location)
        print("Quality:", c.quality_score)
        print("Text:", c.text[:200])

if __name__ == "__main__":
    main()
