import streamlit as st
from utils.memory import load_history, save_history
from utils.rag import retrieve, ask_llm
from utils.highlight import highlight
from utils.file_ingest import save_uploaded_file, ingest_pdf, ingest_audio

st.title("💬 RAG Chat")

user = st.session_state.user
history = load_history(user)

query = st.text_input("Ask a question:")

source_filter = st.multiselect("Source Type", ["pdf", "audio"], default=["pdf", "audio"])
k = st.slider("Context chunks", 4, 20, 8)

if st.button("Ask"):
    chunks = retrieve(query, k=k, source_filter=source_filter)
    context = "\n".join([c[0] for c in chunks])
    answer = ask_llm(query, context)

    history.append({"query": query, "answer": answer, "chunks": chunks})
    save_history(user, history)

# Display chat history
for entry in reversed(history[-10:]):
    st.markdown(f"### ❓ {entry['query']}")
    st.write(entry["answer"])

    with st.expander("Sources"):
        for text, meta, _id in entry["chunks"]:
            st.markdown(f"**{meta['source'].upper()}** — {meta['file']}")
            st.write(highlight(text, entry["query"]))

            if meta["source"] == "audio":
                st.audio(f"data/audio/{meta['file']}", format="audio/mp3")
            elif meta["source"] == "pdf":
                st.markdown(f"Page {meta['page']} | Chunk {meta['chunk_index']}")       