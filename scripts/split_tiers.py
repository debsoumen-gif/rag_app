import os
import json

TRANSCRIPT_DIR = r"C:\rag_app\data\transcripts_json"

tier1_chunks = []   # MP3 transcripts
tier2_chunks = []   # All other scriptures

for filename in os.listdir(TRANSCRIPT_DIR):
    if not filename.endswith(".json"):
        continue

    full_path = os.path.join(TRANSCRIPT_DIR, filename)

    # Load JSON file
    with open(full_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Ensure data is always a list
    if isinstance(data, dict):
        data = [data]
    elif isinstance(data, str):
        data = [data]
    elif not isinstance(data, list):
        continue

    for chunk in data:

        # Case 1: chunk is a dict
        if isinstance(chunk, dict):
            text = chunk.get("text", "")
            source = chunk.get("source", filename)

        # Case 2: chunk is a plain string
        elif isinstance(chunk, str):
            text = chunk
            source = filename

        else:
            continue

        # Tier 1: MP3 transcripts
        if filename.endswith(".mp3.json"):
            tier1_chunks.append((text, source))
        else:
            tier2_chunks.append((text, source))

print("Tier 1 chunks:", len(tier1_chunks))
print("Tier 2+ chunks:", len(tier2_chunks))
