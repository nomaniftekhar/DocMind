"""Personal RAG Assistant — chat with your own documents using Groq + Streamlit."""
import os

import streamlit as st
from fastembed import TextEmbedding
from groq import Groq

from rag import EMBED_MODEL, SUPPORTED, VectorStore

MODELS = {
    "Llama 3.3 70B (best quality)": "llama-3.3-70b-versatile",
    "Llama 3.1 8B (fastest)": "llama-3.1-8b-instant",
}

SYSTEM_PROMPT = (
    "You are a personal assistant that answers questions using the user's own documents. "
    "Use ONLY the provided context. If the answer is not in the context, say you could not "
    "find it in the uploaded documents. Be clear and concise, and mention the source file "
    "names when helpful."
)

st.set_page_config(page_title="Personal RAG Assistant", page_icon="🧠", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model (first run only)...")
def get_embedder() -> TextEmbedding:
    return TextEmbedding(model_name=EMBED_MODEL)


def get_api_key() -> str | None:
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


# ---------- session state ----------
if "store" not in st.session_state:
    st.session_state.store = VectorStore(get_embedder(), persist_dir="data")
if "messages" not in st.session_state:
    st.session_state.messages = []
store: VectorStore = st.session_state.store

# ---------- sidebar ----------
with st.sidebar:
    st.title("🧠 RAG Assistant")

    api_key = get_api_key() or st.text_input(
        "Groq API key", type="password", help="Get one free at console.groq.com"
    )
    model_label = st.selectbox("Model", list(MODELS))
    top_k = st.slider("Chunks to retrieve", 1, 10, 4)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)

    st.divider()
    files = st.file_uploader(
        "Upload documents", type=list(SUPPORTED), accept_multiple_files=True
    )
    if files and st.button("📥 Index documents", use_container_width=True):
        with st.spinner("Indexing..."):
            for f in files:
                if f.name in store.sources:
                    continue
                try:
                    n = store.add_file(f.name, f.getvalue())
                    st.success(f"{f.name}: {n} chunks") if n else st.warning(
                        f"{f.name}: no text found"
                    )
                except Exception as e:
                    st.error(f"{f.name}: {e}")

    if store.sources:
        st.subheader("Indexed files")
        for s in store.sources:
            c1, c2 = st.columns([4, 1])
            c1.caption(s)
            if c2.button("🗑", key=f"del_{s}"):
                store.remove_source(s)
                st.rerun()

    if store.sources and st.button("🧹 Delete all documents", use_container_width=True):
        store.clear()
        st.rerun()

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- main chat ----------
st.header("Chat with your documents")
if not store.sources:
    st.info("Upload and index at least one document from the sidebar to get started.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.caption(s)

if question := st.chat_input("Ask something about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key:
            st.error("Please add your Groq API key in the sidebar.")
            st.stop()
        hits = store.search(question, top_k)
        if not hits:
            reply = "I have no documents to search yet. Please upload and index some first."
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.stop()

        context = "\n\n".join(
            f"[{c.source}{f' p.{c.page}' if c.page else ''}]\n{c.text}" for c, _ in hits
        )
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[-7:-1]
        ]
        messages = (
            [{"role": "system", "content": SYSTEM_PROMPT}]
            + history
            + [{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]
        )

        client = Groq(api_key=api_key)

        def stream():
            resp = client.chat.completions.create(
                model=MODELS[model_label],
                messages=messages,
                temperature=temperature,
                stream=True,
            )
            for chunk in resp:
                yield chunk.choices[0].delta.content or ""

        try:
            answer = st.write_stream(stream())
        except Exception as e:
            st.error(f"Groq API error: {e}")
            st.stop()

        sources = [
            f"**{c.source}{f' (page {c.page})' if c.page else ''}** · score {s:.2f}\n\n> {c.text[:300]}..."
            for c, s in hits
        ]
        with st.expander("Sources"):
            for s in sources:
                st.caption(s)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
