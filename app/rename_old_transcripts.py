from pathlib import Path

TRANSCRIPTS_DIR = Path("data/transcripts_audio")

def normalize_transcript_filenames():
    renamed = 0
    deleted = 0

    for file in TRANSCRIPTS_DIR.glob("*.mp3.json"):
        clean_name = file.with_suffix("")  # removes .json
        clean_name = clean_name.with_suffix(".json")  # replaces .mp3 with .json

        if clean_name.exists():
            print(f"[DELETE] Clean version already exists → removing old: {file.name}")
            file.unlink()
            deleted += 1
        else:
            print(f"[RENAME] {file.name} → {clean_name.name}")
            file.rename(clean_name)
            renamed += 1

    print("\nDone.")
    print(f"Renamed: {renamed}")
    print(f"Deleted duplicates: {deleted}")

if __name__ == "__main__":
    normalize_transcript_filenames()
