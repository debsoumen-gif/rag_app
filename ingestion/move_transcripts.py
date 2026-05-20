import os
import shutil
from pathlib import Path

def main():
    # 1. Define your folders
    source_dir = Path(r"C:\rag_app\data_old\transcripts_json")
    pdf_json_dir = Path(r"C:\rag_app\data\pdf_json")
    mp3_json_dir = Path(r"C:\rag_app\data\mp3_json")

    # 2. Create target folders if they don't exist
    pdf_json_dir.mkdir(parents=True, exist_ok=True)
    mp3_json_dir.mkdir(parents=True, exist_ok=True)

    # 3. Loop over all .json files in source
    for json_file in source_dir.glob("*.json"):
        name = json_file.name  # e.g. "filename.json" or "filename.mp3.json"

        if name.endswith(".mp3.json"):
            # Goes to mp3_json
            target_path = mp3_json_dir / name
            print(f"Moving MP3 JSON: {json_file} -> {target_path}")
            shutil.move(str(json_file), str(target_path))
        else:
            # Plain .json (not .mp3.json) goes to pdf_json
            target_path = pdf_json_dir / name
            print(f"Moving PDF JSON: {json_file} -> {target_path}")
            shutil.move(str(json_file), str(target_path))

    print("Done moving files.")

if __name__ == "__main__":
    main()
