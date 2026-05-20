import streamlit as st
from app_rag import answer_question

st.set_page_config(page_title="Audio + PDF RAG", layout="wide")

st.title("🔍 Audio + PDF RAG Question Answering")

query = st.text_input("Enter your question")

if st.button("Search") and query.strip():
    with st.spinner("Retrieving and generating answer..."):
        answer, ctx = answer_question(query)

    st.subheader("📘 Answer")
    st.write(answer)

    st.subheader("📂 Retrieved Sources")
    for d, m in ctx:
        with st.expander(f"{m['source']} ({m['type']})"):
            st.write(d)
