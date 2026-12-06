"""DocMind — a personal RAG assistant. Chat with your own documents (Groq + FAISS + Streamlit)."""
import os
from datetime import datetime

import streamlit as st
from fastembed import TextEmbedding
from groq import Groq

from rag import EMBED_MODEL, SUPPORTED, VectorStore

APP_NAME = "DocMind"
MODELS = {
    "Llama 3.3 70B (best quality)": "llama-3.3-70b-versatile",
    "Llama 3.1 8B (fastest)": "llama-3.1-8b-instant",
}
FAST_MODEL = "llama-3.1-8b-instant"

SYSTEM_PROMPT = (
    "You are DocMind, a personal assistant that answers questions using the user's own "
    "documents. Use ONLY the numbered context passages provided. Cite the passages you "
    "use inline like [1] or [2]. If the answer is not in the context, say you could not "
    "find it in the uploaded documents instead of guessing. Be clear and concise."
)

st.set_page_config(page_title=f"{APP_NAME} · Personal RAG Assistant", page_icon="🧠", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 900px;}
    [data-testid="stSidebar"] {min-width: 320px;}
    .tagline {color: #6b7280; margin-top: -0.6rem; margin-bottom: 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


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


def rewrite_question(client: Groq, history: list[dict], question: str) -> str:
    """Turn a follow-up like 'what about its cost?' into a standalone search query."""
    if not history:
        return question
    convo = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-4:])
    try:
        r = client.chat.completions.create(
            model=FAST_MODEL,
            temperature=0,
            max_tokens=120,
            messages=[
                {
                    "role": "system",
                    "content": "Rewrite the user's last question as a single standalone search "
                    "query, using the conversation for context. Output ONLY the query.",
                },
                {"role": "user", "content": f"Conversation:\n{convo}\n\nLast question: {question}"},
            ],
        )
        return r.choices[0].message.content.strip().strip('"') or question
    except Exception:
        return question


def chat_to_markdown(messages: list[dict]) -> str:
    lines = [f"# {APP_NAME} chat export", f"_{datetime.now():%Y-%m-%d %H:%M}_", ""]
    for m in messages:
        who = "You" if m["role"] == "user" else APP_NAME
        lines += [f"**{who}:** {m['content']}", ""]
    return "\n".join(lines)


# ---------- state ----------
if "store" not in st.session_state:
    st.session_state.store = VectorStore(get_embedder(), persist_dir="data")
if "messages" not in st.session_state:
    st.session_state.messages = []
store: VectorStore = st.session_state.store

# ---------- sidebar ----------
with st.sidebar:
    st.title(f"🧠 {APP_NAME}")
    st.caption("Your personal knowledge assistant")

    api_key = get_api_key() or st.text_input(
        "Groq API key", type="password", help="Get one free at console.groq.com"
    )

    with st.expander("⚙️ Settings", expanded=False):
        model_label = st.selectbox("Model", list(MODELS))
        top_k = st.slider("Passages to retrieve", 1, 10, 5)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
        hybrid = st.toggle("Hybrid search (semantic + keyword)", value=True)
        rewrite = st.toggle("Smart follow-up questions", value=True)

    st.divider()
    files = st.file_uploader(
        "Add documents", type=list(SUPPORTED), accept_multiple_files=True
    )
    if files and st.button("📥 Index documents", use_container_width=True, type="primary"):
        with st.spinner("Indexing..."):
            for f in files:
                if f.name in store.sources:
                    st.info(f"{f.name}: already indexed")
                    continue
                try:
                    n = store.add_file(f.name, f.getvalue())
                    if n:
                        st.success(f"{f.name}: {n} chunks")
                    else:
                        st.warning(f"{f.name}: no text found (scanned PDF?)")
                except Exception as e:
                    st.error(f"{f.name}: {e}")

    if store.sources:
        c1, c2 = st.columns(2)
        c1.metric("Documents", len(store.sources))
        c2.metric("Chunks", len(store.chunks))
        for s in store.sources:
            a, b = st.columns([5, 1])
            a.caption(f"📄 {s}")
            if b.button("🗑", key=f"del_{s}", help=f"Remove {s}"):
                store.remove_source(s)
                st.rerun()
        if st.button("🧹 Delete all documents", use_container_width=True):
            store.clear()
            st.rerun()

    st.divider()
    if st.session_state.messages:
        st.download_button(
            "💾 Export chat (.md)",
            chat_to_markdown(st.session_state.messages),
            file_name="docmind_chat.md",
            use_container_width=True,
        )
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- main ----------
st.title(f"🧠 {APP_NAME}")
st.markdown('<p class="tagline">Chat with your own documents. Answers come with sources.</p>', unsafe_allow_html=True)

if not store.sources:
    st.info("👈 Add and index at least one document from the sidebar to get started.")
elif not st.session_state.messages:
    st.caption("Try: *Summarize the main points* · *What are the key dates?* · *Explain section 2 simply*")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander(f"Sources ({len(m['sources'])})"):
                for s in m["sources"]:
                    st.markdown(s)

if question := st.chat_input("Ask something about your documents..."):
    history = [
        {"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-6:]
    ]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key:
            st.error("Please add your Groq API key in the sidebar.")
            st.stop()
        if not store.sources:
            reply = "I have no documents to search yet. Please add and index some first."
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.stop()

        client = Groq(api_key=api_key)
        with st.spinner("Searching your documents..."):
            query = rewrite_question(client, history, question) if rewrite else question
            hits = store.search(query, top_k, hybrid=hybrid)

        context = "\n\n".join(
            f"[{i}] ({c.source}{f', p.{c.page}' if c.page else ''})\n{c.text}"
            for i, (c, _) in enumerate(hits, 1)
        )
        messages = (
            [{"role": "system", "content": SYSTEM_PROMPT}]
            + history
            + [{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]
        )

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
            f"**[{i}] {c.source}{f' (page {c.page})' if c.page else ''}** · similarity {sc:.2f}\n\n> {c.text[:350]}..."
            for i, (c, sc) in enumerate(hits, 1)
        ]
        with st.expander(f"Sources ({len(sources)})"):
            if query != question:
                st.caption(f"Searched for: _{query}_")
            for s in sources:
                st.markdown(s)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
