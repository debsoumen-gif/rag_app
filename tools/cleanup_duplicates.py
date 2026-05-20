import json
import hashlib
from pathlib import Path
import shutil

# Paths
ROOT = Path(__file__).resolve().parent.parent
JSON_DIR = ROOT / "data" / "transcripts_json"
DUP_DIR = ROOT / "data" / "duplicates"
DUP_DIR.mkdir(exist_ok=True)

def sha256(text: str):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except:
        return None

def main():
    print("Scanning for duplicate transcript pairs...\n")

    files = list(JSON_DIR.glob("*.json"))
    mp3_files = {f.name.replace(".mp3.json", ""): f for f in files if f.name.endswith(".mp3.json")}
    normal_files = {f.name.replace(".json", ""): f for f in files if not f.name.endswith(".mp3.json")}

    duplicates_found = 0

    for base, mp3_file in mp3_files.items():
        if base in normal_files:
            normal_file = normal_files[base]

            # Load both JSONs
            data1 = load_json(mp3_file)
            data2 = load_json(normal_file)

            if data1 is None or data2 is None:
                continue

            # Compare hashes
            h1 = sha256(json.dumps(data1, sort_keys=True))
            h2 = sha256(json.dumps(data2, sort_keys=True))

            if h1 == h2:
                duplicates_found += 1
                print(f"[DUPLICATE] {normal_file.name} matches {mp3_file.name}")

                # Move the duplicate (non-mp3) file
                shutil.move(str(normal_file), DUP_DIR / normal_file.name)

    print(f"\nDone. {duplicates_found} duplicate files moved to: {DUP_DIR}")

if __name__ == "__main__":
    main()
