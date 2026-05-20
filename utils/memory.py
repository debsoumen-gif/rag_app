import os
import json

PROFILE_DIR = "data/user_profiles"
os.makedirs(PROFILE_DIR, exist_ok=True)


def profile_path(username):
    return os.path.join(PROFILE_DIR, f"{username}.json")


def load_history(username):
    path = profile_path(username)
    if not os.path.exists(path):
        return []
    with open(path, "r") as f:
        return json.load(f)


def save_history(username, history):
    with open(profile_path(username), "w") as f:
        json.dump(history, f, indent=2)
