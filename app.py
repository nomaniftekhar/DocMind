"""DocMind: a personal RAG assistant. Chat with your own documents (Groq + FAISS + Streamlit)."""
import hmac
import html
import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import streamlit as st
from export import chat_to_docx
from fastembed import TextEmbedding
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

SUGGESTIONS = [
    "Summarize the main points",
    "What are the key dates and numbers?",
    "Define the important terms",
    "What should I do next, based on these documents?",
]

LOGO = Path(__file__).parent / "assets" / "logo.png"
LOGO_SVG = (
    '<svg width="34" height="34" viewBox="0 0 34 34" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="34" height="34" rx="9" fill="#1B3A8F"/>'
    '<path d="M10 7h10l5 5v15H9V8a1 1 0 0 1 1-1z" fill="#fff"/><path d="M20 7l5 5h-5z" fill="#C9D3EE"/>'
    '<rect x="11.5" y="17" width="12" height="4.4" fill="#FFE066"/>'
    '<rect x="12" y="13" width="9" height="1.6" fill="#1B3A8F"/><rect x="12" y="18.3" width="12" height="1.6" fill="#1B3A8F"/>'
    '<rect x="12" y="23" width="7" height="1.6" fill="#1B3A8F"/></svg>'
)

st.set_page_config(
    page_title=f"{APP_NAME}: ask your documents",
    page_icon=str(LOGO) if LOGO.exists() else "📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------- styling
# Palette: cool paper, blue-black ink, one deep blue for actions, and a highlighter yellow
# that is only used for things that point at evidence (citation marks, matched words).
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700&family=Figtree:wght@400;500;600&display=swap');
:root {
  --ink: #111827; --muted: #5B6575; --paper: #F6F7F9; --panel: #FFFFFF;
  --line: #D9DEE6; --blue: #1B3A8F; --blue-soft: #E6ECF8; --hl: #FFE066; --hl-soft: #FFFBE6;
}
.stApp { font-family: 'Figtree', system-ui, -apple-system, 'Segoe UI', sans-serif; color: var(--ink); }
.stApp h1, .stApp h2, .stApp h3, .brand span, .hero h2 {
  font-family: 'Bricolage Grotesque', 'Figtree', system-ui, sans-serif; letter-spacing: -0.015em;
}
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container { max-width: 820px; padding-top: 2.4rem; padding-bottom: 7rem; }

/* sidebar */
[data-testid="stSidebar"] { background: #ECEFF4; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1.2rem; }
[data-testid="stSidebar"] h5 { font-size: .98rem; font-weight: 600; margin: 1.3rem 0 .45rem; }
.brand { display: flex; align-items: center; gap: .65rem; margin: 0 0 1.1rem; }
.brand span { font-size: 1.5rem; font-weight: 700; }
.src { display: flex; flex-direction: column; line-height: 1.25; padding: .15rem 0; }
.src-name { font-weight: 500; font-size: .9rem; word-break: break-all; }
.src-meta { color: var(--muted); font-size: .78rem; }

/* masthead and chips */
.masthead h1 { font-size: 2.15rem; font-weight: 700; margin: 0 0 .25rem; padding: 0; }
.masthead p { color: var(--muted); margin: 0 0 .8rem; font-size: 1.02rem; }
.chip { display: inline-block; border: 1px solid var(--line); background: var(--panel); color: var(--muted);
        border-radius: 999px; padding: .12rem .7rem; font-size: .82rem; margin: 0 .35rem .35rem 0; }

/* conversation */
[data-testid="stChatMessage"] { background: transparent; border: none; padding: .45rem 0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--blue-soft); border-radius: 16px 16px 4px 16px; padding: .7rem 1rem; margin-left: 14%;
}
.cite { display: inline-block; min-width: 1.2em; padding: 0 .28em; margin: 0 .08em; border-radius: 3px;
        background: var(--hl); color: #3B2F00; font-size: .76em; font-weight: 600; text-align: center;
        vertical-align: super; line-height: 1.4; }

/* evidence: source cards */
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 6px; background: var(--panel); }
[data-testid="stExpander"] blockquote { border-left: 4px solid var(--hl); background: var(--hl-soft);
  margin: .2rem 0 1rem; padding: .55rem .85rem; border-radius: 2px; color: #2B3340; font-size: .93rem; }
[data-testid="stExpander"] blockquote strong { background: linear-gradient(transparent 52%, var(--hl) 52%);
  font-weight: 600; color: inherit; }

/* controls */
.stButton > button, .stDownloadButton > button { border-radius: 8px; font-weight: 500; border: 1px solid var(--line); }
.stButton > button[kind="primary"] { background: var(--blue); border-color: var(--blue); color: #fff; }
.stButton > button[kind="primary"]:hover { background: #152E73; border-color: #152E73; color: #fff; }
.stMain .stButton > button, section.main .stButton > button {
  justify-content: flex-start; text-align: left; border-radius: 999px; background: var(--panel); }
.stMain .stButton > button:hover, section.main .stButton > button:hover { border-color: var(--blue); color: var(--blue); }
[data-testid="stChatInput"] { border-radius: 14px; border: 1px solid var(--line); background: var(--panel); }
[data-testid="stChatInput"]:focus-within { border-color: var(--blue); box-shadow: 0 0 0 3px rgba(27,58,143,.14); }

/* empty state */
.hero h2 { font-size: 2.1rem; line-height: 1.12; font-weight: 700; margin: .4rem 0 .6rem; }
.hero > p { color: var(--muted); font-size: 1.05rem; max-width: 34rem; margin: 0 0 1.4rem; }
.sample { border: 1px solid var(--line); background: var(--panel); border-radius: 6px; padding: 1rem 1.2rem; margin-bottom: 1.4rem; }
.sample small { color: var(--muted); }
.sample .q { font-weight: 600; margin: .35rem 0 .5rem; }
.sample blockquote { border-left: 4px solid var(--hl); background: var(--hl-soft); margin: .6rem 0 0;
  padding: .5rem .8rem; border-radius: 2px; font-size: .92rem; color: #2B3340; }
.sample blockquote strong { background: linear-gradient(transparent 52%, var(--hl) 52%); font-weight: 600; }
.steps { color: var(--ink); padding-left: 1.2rem; line-height: 1.75; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- helpers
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


_CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.S)


def render_answer(text: str) -> str:
    """Prepare model text for st.markdown(unsafe_allow_html=True).
    Raw HTML in the text is escaped (a document could try to inject markup); only the
    citation marks [1] become styled spans. Code spans are left for the renderer."""
    out = []
    for i, part in enumerate(_CODE.split(text)):
        if i % 2 == 1:
            out.append(part)
            continue
        part = part.replace("&", "&amp;").replace("<", "&lt;")
        out.append(re.sub(r"\[(\d{1,2})\]", r'<span class="cite">\1</span>', part))
    return "".join(out)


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
        st.button(q, key=f"fu_{idx}_{j}", on_click=ask_followup, args=(q,), icon=":material/subdirectory_arrow_right:")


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
        return f"Summarize **{payload}**"
    if kind == "compare":
        a, b, focus = payload
        return f"Compare **{a}** and **{b}**" + (f", focusing on {focus}" if focus else "")
    name, mode, n = payload
    return f"{mode}: {n} from **{name}**"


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
    page = f", page {chunk.page}" if chunk.page else ""
    sim = f", similarity {score:.2f}" if score is not None else ", sampled passage"
    return f"**[{i}] {chunk.source}**{page}{sim}\n\n> {snippet(chunk.text, query)}"


def chips(*labels: str) -> str:
    return "".join(f'<span class="chip">{html.escape(l)}</span>' for l in labels)


def short(name: str, n: int = 44) -> str:
    return name if len(name) <= n else name[: n - 1] + "…"


# ---------------------------------------------------------------- optional password gate
APP_PASSWORD = get_secret("APP_PASSWORD")
if APP_PASSWORD and not st.session_state.get("authed"):
    st.markdown(f'<div class="brand">{LOGO_SVG}<span>{APP_NAME}</span></div>', unsafe_allow_html=True)
    st.markdown("#### This workspace is private")
    pw = st.text_input("Password", type="password")
    if pw:
        if hmac.compare_digest(pw.encode(), APP_PASSWORD.encode()):
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("Wrong password.")
    st.stop()

# ---------------------------------------------------------------- state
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

# ---------------------------------------------------------------- sidebar
# Containers fix the visual order; they are filled in dependency order (settings first).
with st.sidebar:
    st.markdown(f'<div class="brand">{LOGO_SVG}<span>{APP_NAME}</span></div>', unsafe_allow_html=True)
    ws_box = st.container()
    key_box = st.container()
    add_box = st.container()
    src_box = st.container()
    tools_box = st.container()
    settings_box = st.container()
    chat_box = st.container()

with settings_box:
    st.markdown("##### Settings")
    with st.expander("Model, search and answers"):
        model_label = st.selectbox("Model", list(MODELS))
        answer_style = st.selectbox("Answer style", list(STYLES))
        top_k = st.slider("Passages to retrieve", 1, 10, 5)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
        min_sim = st.slider(
            "Relevance threshold", 0.0, 0.8, 0.25, 0.05,
            help="Passages less similar than this are ignored. Lower it if DocMind says it "
            "can't find things that are in your documents.",
        )
        hybrid = st.toggle("Hybrid search (meaning + keywords)", value=True)
        rewrite = st.toggle("Understand follow-up questions", value=True)
        use_rerank = st.toggle(
            "Rerank results", value=True,
            help="A small cross-encoder re-reads the best passages. Downloads ~80 MB on first use.",
        )
        suggest = st.toggle("Suggest next questions", value=True)
        ocr_ok = ocr_available()
        use_ocr = st.toggle(
            "Read scanned pages (OCR)", value=ocr_ok, disabled=not ocr_ok,
            help="Reads text from scanned pages and image files. Slower, runs on CPU."
            if ocr_ok else "OCR libraries are not installed.",
        )

with ws_box:
    st.selectbox(
        "Workspace", WORKSPACES, index=WORKSPACES.index(st.session_state.ws),
        key="ws_picker", on_change=switch_workspace,
        help="Each workspace is a separate knowledge base, e.g. one per course or project.",
    )
    with st.expander("New workspace"):
        st.text_input("Name", key="new_ws", placeholder="e.g. FYP papers")
        st.selectbox(
            "Documents are mostly in", list(EMBED_PROFILES), key="new_ws_lang",
            help="Choose Multilingual for Urdu, Arabic, Hindi and other languages "
            "(cannot be changed later). English mode is more accurate for English text.",
        )
        st.button("Create workspace", on_click=create_workspace, use_container_width=True)

with key_box:
    api_key = get_secret("GROQ_API_KEY") or st.text_input(
        "Groq API key", type="password", help="Get one free at console.groq.com"
    )

with add_box:
    st.markdown("##### Add to this workspace")
    tab_files, tab_web = st.tabs(["Files", "Web page"])
    with tab_files:
        files = st.file_uploader(
            "Files", type=list(SUPPORTED), accept_multiple_files=True, label_visibility="collapsed"
        )
        if files and st.button("Index files", type="primary", use_container_width=True,
                               icon=":material/upload_file:"):
            with st.spinner("Indexing (scanned pages take a while)..."):
                for f in files:
                    if f.name in store.sources:
                        st.info(f"{f.name}: already indexed")
                        continue
                    try:
                        n = store.add_file(f.name, f.getvalue(), ocr=use_ocr)
                        if n:
                            note = f" (OCR on {store.last_ocr_pages} page(s))" if store.last_ocr_pages else ""
                            st.success(f"{f.name}: {n} passages{note}")
                        elif use_ocr:
                            st.warning(f"{f.name}: no readable text found")
                        else:
                            st.warning(f"{f.name}: no text found. Turn on OCR in Settings for scans.")
                    except Exception as e:
                        st.error(f"{f.name}: {e}")
    with tab_web:
        url = st.text_input("Address", placeholder="https://example.com/article", label_visibility="collapsed")
        if st.button("Fetch and index", use_container_width=True, icon=":material/link:") and url.strip():
            url = url.strip()
            if url in store.sources:
                st.info("Already indexed")
            else:
                with st.spinner("Fetching..."):
                    try:
                        title, text = fetch_url(url)
                        n = store.add_text(url, text)
                        if n:
                            st.success(f"{n} passages from: {title[:60]}")
                        else:
                            st.warning("No readable text found on that page.")
                    except Exception as e:
                        st.error(f"Could not add page: {e}")

scope: list[str] = []
with src_box:
    if store.sources:
        st.markdown("##### Sources")
        counts = Counter(c.source for c in store.chunks)
        for s in store.sources:
            left, right = st.columns([6, 1], vertical_alignment="center")
            left.markdown(
                f'<div class="src"><span class="src-name">{html.escape(short(s))}</span>'
                f'<span class="src-meta">{counts[s]} passages</span></div>',
                unsafe_allow_html=True,
            )
            if right.button("", key=f"del_{s}", icon=":material/delete:", help=f"Remove {s}"):
                store.remove_source(s)
                st.rerun()
        scope = st.multiselect(
            "Search only in", store.sources, placeholder="All sources",
            help="Leave empty to search everything.",
        )
        if st.button("Delete all sources", use_container_width=True):
            store.clear()
            st.rerun()

with tools_box:
    if store.sources:
        st.markdown("##### Tools")
        tool_names = ["Summarize a source", "Make study material"]
        if len(store.sources) >= 2:
            tool_names.insert(1, "Compare two sources")
        if hasattr(st, "audio_input"):
            tool_names.append("Ask by voice")
        with st.expander("Open tools"):
            tool = st.selectbox("What do you need?", tool_names)
            if tool == "Summarize a source":
                sum_doc = st.selectbox("Source", store.sources, key="sum_src")
                if st.button("Summarize", use_container_width=True):
                    st.session_state.special_job = ("summary", sum_doc)
            elif tool == "Compare two sources":
                cmp_a = st.selectbox("Source A", store.sources, key="cmp_a")
                cmp_b = st.selectbox("Source B", store.sources, index=1, key="cmp_b")
                cmp_focus = st.text_input("Focus (optional)", key="cmp_focus", placeholder="e.g. methodology")
                if st.button("Compare", use_container_width=True):
                    if cmp_a == cmp_b:
                        st.warning("Pick two different sources.")
                    else:
                        st.session_state.special_job = ("compare", (cmp_a, cmp_b, cmp_focus.strip()))
            elif tool == "Make study material":
                study_src = st.selectbox("Source", store.sources, key="study_src")
                study_mode = st.selectbox(
                    "Create", ["Quiz (multiple choice)", "Flashcards", "Exam questions"], key="study_mode"
                )
                study_n = st.slider("How many", 3, 10, 5, key="study_n")
                if st.button("Generate", use_container_width=True):
                    st.session_state.special_job = ("study", (study_src, study_mode, study_n))
            else:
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

with chat_box:
    if st.session_state.messages:
        st.markdown("##### This conversation")
        c1, c2 = st.columns(2)
        c1.download_button(
            "Markdown", chat_to_markdown(st.session_state.messages),
            file_name="docmind_chat.md", use_container_width=True, icon=":material/download:",
        )
        c2.download_button(
            "Word", chat_to_docx(st.session_state.messages, APP_NAME),
            file_name="docmind_chat.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True, icon=":material/download:",
        )
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            save_chat(st.session_state.ws, [])
            st.rerun()

# ---------------------------------------------------------------- main: masthead
ws_title = "My documents" if st.session_state.ws == "default" else st.session_state.ws
labels = [
    f"{len(store.sources)} source{'s' if len(store.sources) != 1 else ''}",
    f"{len(store.chunks)} passages",
    f"searching {len(scope)} selected" if scope else "searching all sources",
]
if st.session_state.profile != "English":
    labels.append(st.session_state.profile)
st.markdown(
    f'<div class="masthead"><h1>{html.escape(ws_title)}</h1>'
    f"<p>Ask in plain words. Every answer shows where it came from.</p>"
    f"{chips(*labels) if store.sources else ''}</div>",
    unsafe_allow_html=True,
)

ASSISTANT_AVATAR = str(LOGO) if LOGO.exists() else None

if not store.sources:
    st.markdown(
        """
<div class="hero">
  <h2>Ask your notes.<br>See the page it came from.</h2>
  <p>Add PDFs, slides, scans or a web page from the sidebar. DocMind reads them and answers
  only from what they say, with the exact passage shown next to every answer.</p>
  <div class="sample">
    <small>Example</small>
    <div class="q">When is the invoice due?</div>
    <div>The invoice is due in March <span class="cite">1</span>.</div>
    <blockquote><strong>[1] invoice.pdf</strong>, page 2<br>
      Payment is <strong>due</strong> in <strong>March</strong>, within thirty days of delivery.</blockquote>
  </div>
  <ol class="steps">
    <li>Add files or paste a link in the sidebar.</li>
    <li>Choose Index files, then wait for the green confirmation.</li>
    <li>Ask a question below.</li>
  </ol>
</div>
""",
        unsafe_allow_html=True,
    )
elif not st.session_state.messages:
    st.markdown("**Try asking**")
    cols = st.columns(2)
    for i, q in enumerate(SUGGESTIONS):
        cols[i % 2].button(q, key=f"ex_{i}", on_click=ask_followup, args=(q,), use_container_width=True)

# ---------------------------------------------------------------- main: conversation
last_idx = len(st.session_state.messages) - 1
for idx, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"], avatar=ASSISTANT_AVATAR if m["role"] == "assistant" else None):
        if m["role"] == "assistant":
            st.markdown(render_answer(m["content"]), unsafe_allow_html=True)
        else:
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

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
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
                st.caption("The large model is rate-limited right now, so the fast model answered.")
            holder, answer = st.empty(), ""
            for piece in resp:
                answer += piece.choices[0].delta.content or ""
                holder.markdown(render_answer(answer) + " ▌", unsafe_allow_html=True)
            holder.markdown(render_answer(answer), unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Groq API error: {e}")
            st.stop()

        qtext = f"{payload} {query}" if kind == "chat" else None
        sources = [format_source(i, c, sc, qtext) for i, (c, sc) in enumerate(hits, 1)]
        with st.expander(f"Sources ({len(sources)})"):
            if kind == "chat" and query != payload:
                st.caption(f"Searched for: {query}")
            for s in sources:
                st.markdown(s)
        followups = suggest_followups(client, shown, answer) if (suggest and kind == "chat") else []
        add_message(
            {"role": "assistant", "content": answer, "sources": sources, "followups": followups}
        )
        render_followups(len(st.session_state.messages) - 1, followups)
