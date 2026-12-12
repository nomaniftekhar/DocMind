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

VIEWS = ["Chat", "Library", "Study tools", "Settings"]

LOGO = Path(__file__).parent / "assets" / "logo.png"
LOGO_SVG = (
    '<svg width="34" height="34" viewBox="0 0 34 34" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="34" height="34" rx="10" fill="#0F766E"/>'
    '<path d="M10 7h10l5 5v15H9V8a1 1 0 0 1 1-1z" fill="#fff"/><path d="M20 7l5 5h-5z" fill="#99D5CF"/>'
    '<rect x="12" y="14" width="9" height="1.7" fill="#0F766E"/><rect x="12" y="18.5" width="12" height="1.7" fill="#0F766E"/>'
    '<rect x="12" y="23" width="7" height="1.7" fill="#0F766E"/></svg>'
)

LOGO_BIG = LOGO_SVG.replace('width="34" height="34"', 'width="64" height="64"')

st.set_page_config(
    page_title=f"{APP_NAME}: ask your documents",
    page_icon=str(LOGO) if LOGO.exists() else "📄",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------- styling
# Neutral surfaces use translucent greys so the page works in both light and dark mode
# (Streamlit follows the visitor's system setting). One accent colour: deep teal.
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root {
  --accent: #0F766E; --accent-strong: #0B5F59; --accent-soft: rgba(15,118,110,.14);
  --line: rgba(127,127,127,.30); --card: rgba(127,127,127,.07); --radius: 14px;
}
.stApp { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { letter-spacing: -0.02em; font-weight: 650; }
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container { max-width: 820px; padding: 1.4rem 1.2rem 7rem; }

/* header */
.brand { display: flex; align-items: center; gap: .6rem; }
.brand span { font-size: 1.35rem; font-weight: 650; letter-spacing: -0.02em; }

/* accessibility: visible focus, comfortable targets */
.stApp :focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }
.stButton > button, .stDownloadButton > button { min-height: 2.75rem; border-radius: 12px; font-weight: 550; }
.stButton > button[kind="primary"] { background: var(--accent); border-color: var(--accent); color: #fff; }
.stButton > button[kind="primary"]:hover { background: var(--accent-strong); border-color: var(--accent-strong); color: #fff; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: var(--radius); }

/* chips and meta */
.chip { display: inline-block; border: 1px solid var(--line); border-radius: 999px; padding: .15rem .75rem;
        font-size: .85rem; margin: 0 .4rem .4rem 0; opacity: .9; }

/* conversation */
[data-testid="stChatMessage"] { background: transparent; padding: .5rem 0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--accent-soft); border-radius: 18px 18px 6px 18px; padding: .75rem 1.05rem; margin-left: 12%; }
.cite { display: inline-block; min-width: 1.2em; padding: 0 .3em; margin: 0 .08em; border-radius: 6px;
        background: var(--accent-soft); font-size: .75em; font-weight: 650; text-align: center;
        vertical-align: super; line-height: 1.45; color: inherit; border: 1px solid rgba(15,118,110,.35); }
[data-testid="stExpander"] { border-radius: var(--radius); border: 1px solid var(--line); }
[data-testid="stExpander"] blockquote { border-left: 3px solid var(--accent); background: var(--card);
  margin: .2rem 0 1rem; padding: .6rem .9rem; border-radius: 0 10px 10px 0; font-size: .94rem; }
[data-testid="stExpander"] blockquote strong { background: rgba(250,204,21,.40); font-weight: 600;
  color: inherit; border-radius: 3px; padding: 0 .1em; }
[data-testid="stChatInput"] { border-radius: 16px; }
[data-testid="stChatInput"]:focus-within { box-shadow: 0 0 0 3px var(--accent-soft); }

/* follow-up and suggestion buttons read as soft pills */
.suggest .stButton > button, .stMain .followups .stButton > button { border-radius: 999px; font-weight: 500; }

/* onboarding */
.welcome { text-align: center; padding: 2.2rem 1rem 1rem; }
.welcome h2 { font-size: 1.9rem; margin: .9rem 0 .5rem; }
.welcome p { max-width: 30rem; margin: 0 auto 1.2rem; opacity: .8; font-size: 1.05rem; line-height: 1.55; }

@media (max-width: 640px) {
  .block-container { padding: 1rem .8rem 7rem; }
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { margin-left: 0; }
  .welcome h2 { font-size: 1.55rem; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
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
    st.markdown("### This workspace is private")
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

# Settings live on their own page. Streamlit forgets widgets that are not on screen, so every
# setting has a default here and is re-saved on each run to survive switching pages.
OCR_OK = ocr_available()
DEFAULTS = {
    "s_apikey": "", "s_model": list(MODELS)[0], "s_style": "Balanced", "s_temp": 0.2,
    "s_topk": 5, "s_minsim": 0.25, "s_hybrid": True, "s_rewrite": True, "s_rerank": True,
    "s_suggest": True, "s_ocr": OCR_OK, "s_scope": [],
}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)
st.session_state.s_scope = [s for s in st.session_state.s_scope if s in store.sources]
for _k in DEFAULTS:
    st.session_state[_k] = st.session_state[_k]
st.session_state.setdefault("view", "Chat")
C = st.session_state
api_key = get_secret("GROQ_API_KEY") or (C.s_apikey or None)


def go(view: str) -> None:
    st.session_state.view = view


def run_special(job: tuple) -> None:
    st.session_state.special_job = job
    st.session_state.view = "Chat"


# ---------------------------------------------------------------- header (always visible)
h_brand, h_ws, h_new = st.columns([3, 3, 2.4], vertical_alignment="center")
h_brand.markdown(f'<div class="brand">{LOGO_SVG}<span>{APP_NAME}</span></div>', unsafe_allow_html=True)
h_ws.selectbox(
    "Workspace", WORKSPACES, index=WORKSPACES.index(C.ws), key="ws_picker",
    on_change=switch_workspace, label_visibility="collapsed",
    help="Each workspace is a separate knowledge base, e.g. one per course or project.",
)
with h_new.popover("New workspace", icon=":material/add:", use_container_width=True):
    st.text_input("Name", key="new_ws", placeholder="e.g. FYP papers")
    st.selectbox(
        "Documents are mostly in", list(EMBED_PROFILES), key="new_ws_lang",
        help="Choose Multilingual for Urdu, Arabic, Hindi and other languages (cannot be changed "
        "later). English mode is more accurate for English text.",
    )
    st.button("Create workspace", on_click=create_workspace, use_container_width=True)

st.segmented_control("View", VIEWS, key="view", label_visibility="collapsed")
view = C.view or "Chat"
ASSISTANT_AVATAR = str(LOGO) if LOGO.exists() else None


# ---------------------------------------------------------------- Library
def render_library() -> None:
    st.markdown("### Library")
    st.caption("Everything DocMind can answer from lives here.")
    with st.container(border=True):
        st.markdown("**Add files**")
        st.caption("PDF, Word, PowerPoint, CSV, text, Markdown, or photos and scans of pages.")
        files = st.file_uploader(
            "Choose files", type=list(SUPPORTED), accept_multiple_files=True, label_visibility="collapsed"
        )
        if files and st.button(
            f"Index {len(files)} file{'s' if len(files) != 1 else ''}", type="primary",
            use_container_width=True, icon=":material/upload_file:",
        ):
            with st.spinner("Indexing (scanned pages take a while)..."):
                for f in files:
                    if f.name in store.sources:
                        st.info(f"{f.name}: already indexed")
                        continue
                    try:
                        n = store.add_file(f.name, f.getvalue(), ocr=C.s_ocr)
                        if n:
                            note = f" (OCR on {store.last_ocr_pages} page(s))" if store.last_ocr_pages else ""
                            st.success(f"{f.name}: {n} passages{note}")
                        elif C.s_ocr:
                            st.warning(f"{f.name}: no readable text found")
                        else:
                            st.warning(f"{f.name}: no text found. Turn on OCR in Settings for scans.")
                    except Exception as e:
                        st.error(f"{f.name}: {e}")
    with st.container(border=True):
        st.markdown("**Add a web page**")
        url = st.text_input("Web address", placeholder="https://example.com/article", label_visibility="collapsed")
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

    if store.sources:
        st.markdown(f"#### Your sources ({len(store.sources)})")
        counts = Counter(c.source for c in store.chunks)
        for s in store.sources:
            with st.container(border=True):
                left, right = st.columns([5, 2], vertical_alignment="center")
                left.markdown(f"**{html.escape(short(s, 52))}**  \n{counts[s]} passages")
                if right.button("Remove", key=f"del_{s}", icon=":material/delete:", use_container_width=True):
                    store.remove_source(s)
                    st.rerun()
        st.button("Ask a question", type="primary", on_click=go, args=("Chat",),
                  icon=":material/chat:", use_container_width=True)
        with st.expander("Remove everything"):
            st.caption("This deletes every source in this workspace. Your chat history stays.")
            if st.button("Delete all sources"):
                store.clear()
                st.rerun()


# ---------------------------------------------------------------- Study tools
def render_study() -> None:
    st.markdown("### Study tools")
    st.caption("One click, one result. Answers appear in the chat.")
    if not store.sources:
        st.info("Add a source in the Library first.")
        st.button("Open Library", on_click=go, args=("Library",), icon=":material/folder_open:")
        return
    with st.container(border=True):
        st.markdown("**Summarize a source**")
        sum_src = st.selectbox("Source", store.sources, key="sum_src")
        st.button("Summarize", key="b_sum", on_click=run_special, args=(("summary", sum_src),),
                  type="primary", use_container_width=True)
    with st.container(border=True):
        st.markdown("**Compare two sources**")
        if len(store.sources) < 2:
            st.caption("Add a second source to compare.")
        else:
            cmp_a = st.selectbox("First source", store.sources, key="cmp_a")
            cmp_b = st.selectbox("Second source", store.sources, index=1, key="cmp_b")
            cmp_focus = st.text_input("Focus (optional)", key="cmp_focus", placeholder="e.g. methodology")
            if cmp_a == cmp_b:
                st.caption("Pick two different sources.")
            st.button("Compare", key="b_cmp", on_click=run_special,
                      args=(("compare", (cmp_a, cmp_b, cmp_focus.strip())),),
                      type="primary", use_container_width=True, disabled=cmp_a == cmp_b)
    with st.container(border=True):
        st.markdown("**Make study material**")
        study_src = st.selectbox("Source", store.sources, key="study_src")
        study_mode = st.selectbox(
            "Create", ["Quiz (multiple choice)", "Flashcards", "Exam questions"], key="study_mode"
        )
        study_n = st.slider("How many", 3, 10, 5, key="study_n")
        st.button("Generate", key="b_study", on_click=run_special,
                  args=(("study", (study_src, study_mode, study_n)),),
                  type="primary", use_container_width=True)


# ---------------------------------------------------------------- Settings
def render_settings() -> None:
    st.markdown("### Settings")
    st.caption("Saved while this tab stays open.")
    st.markdown("#### Groq connection")
    if get_secret("GROQ_API_KEY"):
        st.success("Using the API key from this app's secrets.")
    else:
        st.text_input("Groq API key", type="password", key="s_apikey",
                      help="Get one free at console.groq.com")
    st.markdown("#### Answers")
    st.selectbox("Model", list(MODELS), key="s_model")
    st.selectbox("Answer style", list(STYLES), key="s_style")
    st.slider("Creativity", 0.0, 1.0, step=0.05, key="s_temp",
              help="Low is more literal and consistent. High is looser.")
    st.toggle("Suggest next questions", key="s_suggest")
    st.markdown("#### Search")
    st.slider("Passages to retrieve", 1, 10, key="s_topk")
    st.slider(
        "Relevance threshold", 0.0, 0.8, step=0.05, key="s_minsim",
        help="Passages less similar than this are ignored. Lower it if DocMind says it "
        "can't find things that are in your documents.",
    )
    st.multiselect("Search only in", store.sources, key="s_scope", placeholder="All sources",
                   help="Leave empty to search everything.")
    st.toggle("Hybrid search (meaning plus keywords)", key="s_hybrid")
    st.toggle("Understand follow-up questions", key="s_rewrite")
    st.toggle("Rerank results", key="s_rerank",
              help="A small model re-reads the best passages. Downloads about 80 MB on first use.")
    st.markdown("#### Reading files")
    st.toggle(
        "Read scanned pages (OCR)", key="s_ocr", disabled=not OCR_OK,
        help="Reads text from scanned pages and image files. Slower, runs on CPU."
        if OCR_OK else "OCR libraries are not installed.",
    )
    st.caption(f"Workspace folder: data/{C.ws}  ·  Language mode: {C.profile}")


# ---------------------------------------------------------------- Chat
def render_chat() -> None:
    scope = C.s_scope
    if not store.sources:
        st.markdown(
            f'<div class="welcome">{LOGO_BIG}'
            "<h2>Ask your documents</h2>"
            "<p>Add PDFs, slides, scans or a web page. DocMind answers only from what they say "
            "and shows the exact passage behind every answer.</p></div>",
            unsafe_allow_html=True,
        )
        _, mid, _ = st.columns([1, 2, 1])
        mid.button("Add your first document", type="primary", on_click=go, args=("Library",),
                   icon=":material/upload_file:", use_container_width=True)
    else:
        labels = [
            f"{len(store.sources)} source{'s' if len(store.sources) != 1 else ''}",
            f"searching {len(scope)} selected" if scope else "searching all sources",
        ]
        if C.profile != "English":
            labels.append(C.profile)
        top_l, top_r = st.columns([5, 2], vertical_alignment="center")
        top_l.markdown(chips(*labels), unsafe_allow_html=True)
        if st.session_state.messages:
            with top_r.popover("Export", icon=":material/download:", use_container_width=True):
                st.download_button(
                    "Download as Markdown", chat_to_markdown(st.session_state.messages),
                    file_name="docmind_chat.md", use_container_width=True, icon=":material/description:",
                )
                st.download_button(
                    "Download as Word", chat_to_docx(st.session_state.messages, APP_NAME),
                    file_name="docmind_chat.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True, icon=":material/article:",
                )
                if st.button("Clear conversation", use_container_width=True, icon=":material/delete_sweep:"):
                    st.session_state.messages = []
                    save_chat(st.session_state.ws, [])
                    st.rerun()
        if not st.session_state.messages:
            st.markdown("**Try asking**")
            cols = st.columns(2)
            for i, q in enumerate(SUGGESTIONS):
                cols[i % 2].button(q, key=f"ex_{i}", on_click=ask_followup, args=(q,), use_container_width=True)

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

    if store.sources and hasattr(st, "audio_input"):
        with st.expander("Ask by voice"):
            audio = st.audio_input("Record your question", key="voice")
            if audio is not None:
                audio_bytes = audio.getvalue()
                if hash(audio_bytes) != st.session_state.get("last_voice"):
                    st.session_state.last_voice = hash(audio_bytes)
                    if not api_key:
                        st.error("Add your Groq API key in Settings first.")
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

    question = st.chat_input("Ask something about your documents...") or st.session_state.pop(
        "pending_q", None
    )
    special = st.session_state.pop("special_job", None)
    job = special or (("chat", question) if question else None)
    if job:
        run_job(*job)


def run_job(kind: str, payload) -> None:
    scope = C.s_scope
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
            st.error("Add your Groq API key in Settings to get answers.")
            st.button("Open Settings", on_click=go, args=("Settings",), icon=":material/settings:")
            st.stop()
        if not store.sources:
            reply = "I have no sources to search yet. Add some in the Library first."
            st.markdown(reply)
            add_message({"role": "assistant", "content": reply})
            st.stop()

        client = Groq(api_key=api_key)
        query = payload

        if kind == "chat":
            with st.spinner("Searching your documents..."):
                query = rewrite_question(client, history, payload) if C.s_rewrite else payload
                found = store.search(
                    query, C.s_topk * 3 if C.s_rerank else C.s_topk,
                    hybrid=C.s_hybrid, sources=scope or None,
                )
                hits = [(c, s) for c, s in found if s >= C.s_minsim]
                if C.s_rerank and EMBED_PROFILES[C.profile]["rerank"]:
                    hits = rerank(query, hits)[: C.s_topk]
            task = f"Question: {payload}"
        else:
            hits, task = gather_special(store, kind, payload, C.s_hybrid)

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
        style = STYLES[C.s_style] if kind == "chat" else ""
        messages = (
            [{"role": "system", "content": SYSTEM_PROMPT + (" " + style if style else "")}]
            + history
            + [{"role": "user", "content": f"Context:\n{context}\n\n{task}"}]
        )

        model = MODELS[C.s_model]
        try:
            resp, used_model = open_stream(client, model, messages, C.s_temp)
            if used_model != model:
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
        followups = suggest_followups(client, shown, answer) if (C.s_suggest and kind == "chat") else []
        add_message(
            {"role": "assistant", "content": answer, "sources": sources, "followups": followups}
        )
        render_followups(len(st.session_state.messages) - 1, followups)


# ---------------------------------------------------------------- route
{"Chat": render_chat, "Library": render_library, "Study tools": render_study,
 "Settings": render_settings}[view]()
