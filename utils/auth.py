import os
import json

USER_DIR = "data/user_profiles"
os.makedirs(USER_DIR, exist_ok=True)

USER_FILE = os.path.join(USER_DIR, "users.json")

# Create default admin user if missing
if not os.path.exists(USER_FILE):
    with open(USER_FILE, "w") as f:
        json.dump({"admin": "admin123"}, f)


def load_users():
    with open(USER_FILE, "r") as f:
        return json.load(f)


def login_user(username, password):
    users = load_users()
    return username in users and users[username] == password


def is_authenticated():
    return "auth" in st.session_state and st.session_state.auth
