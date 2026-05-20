from pathlib import Path
from .ingest_mp3 import ingest_mp3_json

def main():
    # adjust this path to one real mp3 json you showed me earlier
    path = Path("data/mp3_json/1989_89-012-The Correct Anchorage (Mumbai)-BG_8_28-dt_89_07_09.mp3.json")
    chunks = ingest_mp3_json(str(path), teacher="Prabhupada", work="Bhagavad-gita 2.12 London 1973-08-18")

    print(f"Loaded {len(chunks)} chunks")
    for c in chunks[:5]:
        print("----")
        print("ID:", c.id)
        print("Teacher:", c.teacher)
        print("Work:", c.work)
        print("Location:", c.location)
        print("Quality:", c.quality_score)
        print("Text:", c.text[:200])

if __name__ == "__main__":
    main()
