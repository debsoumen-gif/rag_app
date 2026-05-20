from pathlib import Path

PDF_DIR = Path("data/transcripts_pdf")

def normalize_pdf_transcripts():
    renamed = 0
    deleted = 0

    for f in PDF_DIR.glob("*.pdf.json"):
        clean = f.with_suffix("").with_suffix(".json")

        if clean.exists():
            print(f"[DELETE] Duplicate exists → removing {f.name}")
            f.unlink()
            deleted += 1
        else:
            print(f"[RENAME] {f.name} → {clean.name}")
            f.rename(clean)
            renamed += 1

    print(f"Renamed: {renamed}, Deleted: {deleted}")

if __name__ == "__main__":
    normalize_pdf_transcripts()
