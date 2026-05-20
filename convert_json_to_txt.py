import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
JSON_DIR = BASE / "data" / "transcripts_audio"
TXT_DIR = BASE / "data" / "transcripts_text"

TXT_DIR.mkdir(parents=True, exist_ok=True)

def convert_one(json_path: Path):
    data = json.loads(json_path.read_text(encoding="utf-8"))

    segments = data.get("segments", [])
    lines = [seg.get("text", "").strip() for seg in segments if seg.get("text")]

    full_text = "\n".join(lines)

    out_path = TXT_DIR / (json_path.stem + ".txt")
    out_path.write_text(full_text, encoding="utf-8")

    print(f"Converted: {json_path.name} → {out_path.name}")

def main():
    json_files = sorted(JSON_DIR.glob("*.json"))
    print(f"Found {len(json_files)} JSON transcripts")

    for jf in json_files:
        convert_one(jf)

if __name__ == "__main__":
    main()
