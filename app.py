"""DocMind — a personal RAG assistant. Chat with your own documents (Groq + FAISS + Streamlit)."""
import hmac
import json
import os
from datetime import datetime

import streamlit as st
from fastembed import TextEmbedding
from export import chat_to_docx
from groq import Groq, RateLimitError

from rag import (
    DATA_ROOT,
    EMBED_PROFILES,
    SUPPORTED,
    VectorStore,
    fetch_url,
    list_workspaces,
    ocr_available,
    read_profile,
    rerank,
    safe_name,
    snippet,
    transcribe,
    write_profile,
)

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

STYLES = {
    "Balanced": "",
    "Concise": "Answer in at most three sentences.",
    "Detailed": "Give a thorough, well-structured answer, using headings where useful.",
    "Bullet points": "Answer as clear, scannable bullet points.",
    "Explain simply": "Explain in simple words, as if to a beginner, with one short example.",
    "Exam-style": "Answer the way a strong exam answer would: define, explain, give an example, conclude.",
}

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
def get_embedder(model_name: str) -> TextEmbedding:
    return TextEmbedding(model_name=model_name)


def get_secret(name: str) -> str | None:
    """Read a setting from Streamlit secrets, falling back to environment variables."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name)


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


def suggest_followups(client: Groq, question: str, answer: str) -> list[str]:
    """Three short next questions the user might ask (fast model, best effort)."""
    try:
        r = client.chat.completions.create(
            model=FAST_MODEL,
            temperature=0.5,
            max_tokens=120,
            messages=[
                {
                    "role": "system",
                    "content": "Suggest 3 short follow-up questions the user could ask next about "
                    "their documents. One per line. No numbering, no extra text.",
                },
                {"role": "user", "content": f"Question: {question}\n\nAnswer: {answer[:1200]}"},
            ],
        )
        lines = [ln.strip(" -•*\t0123456789.)") for ln in r.choices[0].message.content.splitlines()]
        return [ln for ln in lines if 8 < len(ln) < 140][:3]
    except Exception:
        return []


def open_stream(client: Groq, model: str, messages: list[dict], temperature: float):
    """Start a streaming completion; if the big model is rate-limited, retry on the fast one."""
    try:
        return client.chat.completions.create(
            model=model, messages=messages, temperature=temperature, stream=True
        ), model
    except RateLimitError:
        if model == FAST_MODEL:
            raise
        return client.chat.completions.create(
            model=FAST_MODEL, messages=messages, temperature=temperature, stream=True
        ), FAST_MODEL


def ask_followup(q: str) -> None:
    st.session_state.pending_q = q


def render_followups(idx: int, followups: list[str]) -> None:
    for j, q in enumerate(followups):
        st.button(f"↪ {q}", key=f"fu_{idx}_{j}", on_click=ask_followup, args=(q,))


def chat_path(ws: str):
    return DATA_ROOT / ws / "chat.json"


def load_chat(ws: str) -> list[dict]:
    try:
        return json.loads(chat_path(ws).read_text(encoding="utf-8"))
    except Exception:
        return []


def save_chat(ws: str, messages: list[dict]) -> None:
    try:
        p = chat_path(ws)
        p.parent.mkdir(parents=True, exist_ok=True)
        if messages:
            p.write_text(json.dumps(messages[-200:], ensure_ascii=False), encoding="utf-8")
        else:
            p.unlink(missing_ok=True)
    except Exception:
        pass


def add_message(msg: dict) -> None:
    st.session_state.messages.append(msg)
    save_chat(st.session_state.ws, st.session_state.messages)


def switch_workspace() -> None:
    st.session_state.ws = st.session_state.ws_picker
    st.session_state.messages = load_chat(st.session_state.ws)


def create_workspace() -> None:
    name = safe_name(st.session_state.get("new_ws", ""))
    if name:
        (DATA_ROOT / name).mkdir(parents=True, exist_ok=True)
        write_profile(DATA_ROOT / name, st.session_state.get("new_ws_lang", "English"))
        st.session_state.ws = st.session_state.ws_picker = name
        st.session_state.messages = []
    st.session_state.new_ws = ""


def describe_job(kind: str, payload) -> str:
    """What the user 'asked', shown in the chat for button-driven jobs."""
    if kind == "chat":
        return payload
    if kind == "summary":
        return f"📝 Summarize **{payload}**"
    if kind == "compare":
        a, b, focus = payload
        return f"⚖️ Compare **{a}** and **{b}**" + (f" (focus: {focus})" if focus else "")
    name, mode, n = payload
    return f"🎓 {mode} ({n}) from **{name}**"


def gather_special(store: VectorStore, kind: str, payload, hybrid: bool):
    """Return (passages, task instructions) for summary / compare / study jobs."""
    if kind == "summary":
        return [(c, None) for c in store.sample_chunks(payload, 12)], (
            f"Task: Write a structured summary of the source '{payload}': a short overview, "
            "then key points as bullets, then a one-line takeaway. Cite passages like [1]."
        )
    if kind == "compare":
        a, b, focus = payload
        if focus:
            hits = store.search(focus, 4, hybrid=hybrid, sources=[a]) + store.search(
                focus, 4, hybrid=hybrid, sources=[b]
            )
        else:
            hits = [(c, None) for c in store.sample_chunks(a, 5) + store.sample_chunks(b, 5)]
        return hits, (
            f"Task: Compare the sources '{a}' and '{b}'"
            + (f", focusing on: {focus}" if focus else "")
            + ". Start with one sentence about each, then a markdown table of the key "
            "similarities and differences, then a one-line conclusion. Cite passages like [1]."
        )
    name, mode, n = payload
    hits = [(c, None) for c in store.sample_chunks(name, 12)]
    if mode.startswith("Quiz"):
        task = (
            f"Task: Create {n} multiple-choice questions (options A to D) that test understanding "
            f"of the source '{name}'. List all questions first, then a line with ---, then an "
            "'Answer key' giving the correct letter and a one-sentence explanation citing [1] etc."
        )
    elif mode.startswith("Flash"):
        task = (
            f"Task: Create {n} study flashcards from the source '{name}'. Format each as "
            "'**Q:** question' on one line and '**A:** short answer' on the next, separated by a "
            "blank line."
        )
    else:
        task = (
            f"Task: Write {n} exam-style short-answer questions about the source '{name}', each "
            "followed by a model answer of 2-3 sentences that cites passages like [1]."
        )
    return hits, task


def format_source(i: int, chunk, score, query: str | None = None) -> str:
    page = f" (page {chunk.page})" if chunk.page else ""
    sim = f" · similarity {score:.2f}" if score is not None else " · sampled passage"
    return f"**[{i}] {chunk.source}{page}**{sim}\n\n> {snippet(chunk.text, query)}"


# ---------- optional password gate ----------
APP_PASSWORD = get_secret("APP_PASSWORD")
if APP_PASSWORD and not st.session_state.get("authed"):
    st.title(f"🧠 {APP_NAME}")
    pw = st.text_input("Password", type="password")
    if pw:
        if hmac.compare_digest(pw.encode(), APP_PASSWORD.encode()):
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("Wrong password.")
    st.stop()

# ---------- state ----------
WORKSPACES = list_workspaces()
if st.session_state.get("ws") not in WORKSPACES:
    st.session_state.ws = "default"
if st.session_state.get("store_ws") != st.session_state.ws:
    _profile = read_profile(DATA_ROOT / st.session_state.ws)
    _p = EMBED_PROFILES[_profile]
    st.session_state.store = VectorStore(
        get_embedder(_p["model"]),
        persist_dir=str(DATA_ROOT / st.session_state.ws),
        chunk_size=_p["chunk"],
        overlap=_p["overlap"],
    )
    st.session_state.profile = _profile
    st.session_state.store_ws = st.session_state.ws
if "messages" not in st.session_state:
    st.session_state.messages = load_chat(st.session_state.ws)
store: VectorStore = st.session_state.store

# ---------- sidebar ----------
with st.sidebar:
    st.title(f"🧠 {APP_NAME}")
    st.caption("Your personal knowledge assistant")

    st.selectbox(
        "Workspace", WORKSPACES, index=WORKSPACES.index(st.session_state.ws),
        key="ws_picker", on_change=switch_workspace,
        help="Each workspace is a separate knowledge base, e.g. one per course or project.",
    )
    with st.expander("➕ New workspace"):
        st.text_input("Name", key="new_ws", placeholder="e.g. FYP papers")
        st.selectbox(
            "Documents are mostly in", list(EMBED_PROFILES), key="new_ws_lang",
            help="Choose Multilingual for Urdu, Arabic, Hindi and other languages "
            "(cannot be changed later). English mode is more accurate for English text.",
        )
        st.button("Create", on_click=create_workspace, use_container_width=True)
    if st.session_state.profile != "English":
        st.caption(f"🌍 Language mode: {st.session_state.profile}")

    api_key = get_secret("GROQ_API_KEY") or st.text_input(
        "Groq API key", type="password", help="Get one free at console.groq.com"
    )

    with st.expander("⚙️ Settings", expanded=False):
        model_label = st.selectbox("Model", list(MODELS))
        top_k = st.slider("Passages to retrieve", 1, 10, 5)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
        answer_style = st.selectbox("Answer style", list(STYLES))
        min_sim = st.slider(
            "Relevance threshold", 0.0, 0.8, 0.25, 0.05,
            help="Passages less similar than this are ignored. Lower it if DocMind says it "
            "can't find things that are in your documents.",
        )
        hybrid = st.toggle("Hybrid search (semantic + keyword)", value=True)
        rewrite = st.toggle("Smart follow-up questions", value=True)
        use_rerank = st.toggle(
            "Rerank results (more accurate)", value=True,
            help="A small cross-encoder re-reads the best passages. Downloads ~80 MB on first use.",
        )
        suggest = st.toggle("Suggest next questions", value=True)

    if hasattr(st, "audio_input"):
        with st.expander("🎤 Ask by voice"):
            audio = st.audio_input("Record your question", key="voice")
            if audio is not None:
                audio_bytes = audio.getvalue()
                if hash(audio_bytes) != st.session_state.get("last_voice"):
                    st.session_state.last_voice = hash(audio_bytes)
                    if not api_key:
                        st.error("Add your Groq API key first.")
                    else:
                        try:
                            with st.spinner("Transcribing..."):
                                heard = transcribe(Groq(api_key=api_key), audio_bytes)
                            if heard:
                                st.session_state.pending_q = heard
                            else:
                                st.warning("Could not hear anything. Try again.")
                        except Exception as e:
                            st.error(f"Transcription failed: {e}")
        ocr_ok = ocr_available()
        use_ocr = st.toggle(
            "OCR for scanned PDFs & images", value=ocr_ok, disabled=not ocr_ok,
            help="Reads text from scanned pages and image files. Slower, runs on CPU."
            if ocr_ok else "OCR libraries are not installed.",
        )

    st.divider()
    files = st.file_uploader(
        "Add documents", type=list(SUPPORTED), accept_multiple_files=True
    )
    if files and st.button("📥 Index documents", use_container_width=True, type="primary"):
        with st.spinner("Indexing (OCR on scans can take a while)..."):
            for f in files:
                if f.name in store.sources:
                    st.info(f"{f.name}: already indexed")
                    continue
                try:
                    n = store.add_file(f.name, f.getvalue(), ocr=use_ocr)
                    if n:
                        note = f" (OCR on {store.last_ocr_pages} page(s))" if store.last_ocr_pages else ""
                        st.success(f"{f.name}: {n} chunks{note}")
                    elif use_ocr:
                        st.warning(f"{f.name}: no readable text found")
                    else:
                        st.warning(f"{f.name}: no text found. Turn on OCR in Settings for scans.")
                except Exception as e:
                    st.error(f"{f.name}: {e}")

    with st.expander("🌐 Add a web page"):
        url = st.text_input("URL", placeholder="https://example.com/article")
        if st.button("Fetch & index", use_container_width=True) and url.strip():
            url = url.strip()
            if url in store.sources:
                st.info("Already indexed")
            else:
                with st.spinner("Fetching..."):
                    try:
                        title, text = fetch_url(url)
                        n = store.add_text(url, text)
                        st.success(f"{n} chunks from: {title[:60]}") if n else st.warning(
                            "No readable text found on that page."
                        )
                    except Exception as e:
                        st.error(f"Could not add page: {e}")

    if store.sources:
        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Sources", len(store.sources))
        c2.metric("Chunks", len(store.chunks))
        for s in store.sources:
            a, b = st.columns([5, 1])
            a.caption(f"{'🌐' if s.startswith('http') else '📄'} {s[:48]}")
            if b.button("🗑", key=f"del_{s}", help=f"Remove {s}"):
                store.remove_source(s)
                st.rerun()

        scope = st.multiselect(
            "Limit search to", store.sources, placeholder="All sources",
            help="Leave empty to search everything.",
        )
        sum_doc = st.selectbox("Summarize a source", store.sources)
        if st.button("📝 Summarize", use_container_width=True):
            st.session_state.special_job = ("summary", sum_doc)
        if len(store.sources) >= 2:
            with st.expander("⚖️ Compare two sources"):
                cmp_a = st.selectbox("Source A", store.sources, key="cmp_a")
                cmp_b = st.selectbox("Source B", store.sources, index=1, key="cmp_b")
                cmp_focus = st.text_input("Focus (optional)", key="cmp_focus", placeholder="e.g. methodology")
                if st.button("Compare", use_container_width=True):
                    if cmp_a == cmp_b:
                        st.warning("Pick two different sources.")
                    else:
                        st.session_state.special_job = ("compare", (cmp_a, cmp_b, cmp_focus.strip()))
        with st.expander("🎓 Study tools"):
            study_src = st.selectbox("Source", store.sources, key="study_src")
            study_mode = st.selectbox(
                "Create", ["Quiz (multiple choice)", "Flashcards", "Exam questions"], key="study_mode"
            )
            study_n = st.slider("How many", 3, 10, 5, key="study_n")
            if st.button("Generate", use_container_width=True):
                st.session_state.special_job = ("study", (study_src, study_mode, study_n))
        if st.button("🧹 Delete everything", use_container_width=True):
            store.clear()
            st.rerun()
    else:
        scope = []

    st.divider()
    if st.session_state.messages:
        st.download_button(
            "💾 Export chat (.md)",
            chat_to_markdown(st.session_state.messages),
            file_name="docmind_chat.md",
            use_container_width=True,
        )
        st.download_button(
            "📄 Export chat (.docx)",
            chat_to_docx(st.session_state.messages, APP_NAME),
            file_name="docmind_chat.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        save_chat(st.session_state.ws, [])
        st.rerun()

# ---------- main ----------
st.title(f"🧠 {APP_NAME}")
st.markdown('<p class="tagline">Chat with your own documents. Answers come with sources.</p>', unsafe_allow_html=True)

if not store.sources:
    st.info("👈 Add and index a document or web page from the sidebar to get started.")
elif not st.session_state.messages:
    st.caption("Try: *Summarize the main points* · *What are the key dates?* · *Explain section 2 simply*")

last_idx = len(st.session_state.messages) - 1
for idx, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander(f"Sources ({len(m['sources'])})"):
                for s in m["sources"]:
                    st.markdown(s)
        if m.get("followups") and idx == last_idx:
            render_followups(idx, m["followups"])

question = st.chat_input("Ask something about your documents...") or st.session_state.pop(
    "pending_q", None
)
special = st.session_state.pop("special_job", None)
job = special or (("chat", question) if question else None)

if job:
    kind, payload = job
    shown = describe_job(kind, payload)
    history = (
        [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-6:]]
        if kind == "chat" else []
    )
    add_message({"role": "user", "content": shown})
    with st.chat_message("user"):
        st.markdown(shown)

    with st.chat_message("assistant"):
        if not api_key:
            st.error("Please add your Groq API key in the sidebar.")
            st.stop()
        if not store.sources:
            reply = "I have no sources to search yet. Please add and index some first."
            st.markdown(reply)
            add_message({"role": "assistant", "content": reply})
            st.stop()

        client = Groq(api_key=api_key)
        query = payload

        if kind == "chat":
            with st.spinner("Searching your documents..."):
                query = rewrite_question(client, history, payload) if rewrite else payload
                found = store.search(
                    query, top_k * 3 if use_rerank else top_k, hybrid=hybrid, sources=scope or None
                )
                hits = [(c, s) for c, s in found if s >= min_sim]
                if use_rerank and EMBED_PROFILES[st.session_state.profile]["rerank"]:
                    hits = rerank(query, hits)[:top_k]
            task = f"Question: {payload}"
        else:
            hits, task = gather_special(store, kind, payload, hybrid)

        if not hits:
            reply = (
                "I couldn't find anything relevant in your sources for that. Try rephrasing, "
                "or lower the relevance threshold in Settings."
            )
            st.markdown(reply)
            add_message({"role": "assistant", "content": reply})
            st.stop()

        context = "\n\n".join(
            f"[{i}] ({c.source}{f', p.{c.page}' if c.page else ''})\n{c.text}"
            for i, (c, _) in enumerate(hits, 1)
        )
        messages = (
            [{"role": "system", "content": SYSTEM_PROMPT + (" " + STYLES[answer_style] if kind == "chat" else "")}]
            + history
            + [{"role": "user", "content": f"Context:\n{context}\n\n{task}"}]
        )

        try:
            resp, used_model = open_stream(client, MODELS[model_label], messages, temperature)
            if used_model != MODELS[model_label]:
                st.caption("⚡ The large model is rate-limited right now, so the fast model answered.")
            answer = st.write_stream(c.choices[0].delta.content or "" for c in resp)
        except Exception as e:
            st.error(f"Groq API error: {e}")
            st.stop()

        qtext = f"{payload} {query}" if kind == "chat" else None
        sources = [format_source(i, c, sc, qtext) for i, (c, sc) in enumerate(hits, 1)]
        with st.expander(f"Sources ({len(sources)})"):
            if kind == "chat" and query != payload:
                st.caption(f"Searched for: _{query}_")
            for s in sources:
                st.markdown(s)
        followups = suggest_followups(client, shown, answer) if (suggest and kind == "chat") else []
        add_message(
            {"role": "assistant", "content": answer, "sources": sources, "followups": followups}
        )
        render_followups(len(st.session_state.messages) - 1, followups)
