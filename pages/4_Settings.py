import streamlit as st
from utils.memory import load_history, save_history

st.title("⚙️ Settings")

user = st.session_state.user

if st.button("Clear Chat History"):
    save_history(user, [])
    st.success("History cleared")
