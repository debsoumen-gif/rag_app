import json

with open("data/metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

print("Metadata entries:", len(meta))
