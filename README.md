# 🧠 DocMind: Personal RAG Assistant

**DocMind** lets you chat with your own documents (PDF, DOCX, TXT, MD) using **Retrieval-Augmented Generation**.
Built with **Groq** (fast Llama 3 inference), **FAISS** (persistent memory) and **Streamlit**.
If the answer is not in your documents, DocMind says so instead of guessing.

## How it works

1. **Upload** documents or paste a URL → text is extracted and split into overlapping chunks.
2. **Embed** chunks locally with `BAAI/bge-small-en-v1.5` (FastEmbed, CPU, no torch needed).
3. **Store, retrieve & rerank** vectors in a persistent **FAISS** index (saved to `data/`). Search is **hybrid**: semantic similarity plus BM25 keyword matching, merged with Reciprocal Rank Fusion, then re-ordered by a cross-encoder (`ms-marco-MiniLM`, downloaded on first use).
4. **Generate** a grounded answer with Groq's Llama models, streamed live, with numbered citations like [1] linked to the sources.

```
Documents → Chunking → Embeddings → Vector search → Groq LLM → Answer + sources
```

## Features

- Workspaces: separate knowledge bases (one per course or project), each with its own index and saved chat history
- Multilingual workspaces (Urdu, Arabic, Hindi and 50+ languages) with a matching embedding model
- Ask by voice: record a question and Groq Whisper transcribes it
- Source previews centred on the matching text, with your keywords highlighted
- Structure-aware chunking that keeps paragraphs and sentences together
- Hybrid search (semantic + keyword) for better recall on names, numbers and codes
- Reranking with a small cross-encoder so the best passages reach the model first
- Clickable follow-up question suggestions after each answer
- Answer styles: concise, detailed, bullet points, explain simply, exam-style
- Compare two sources side by side, with a similarities/differences table
- Study tools: generate quizzes, flashcards or exam questions from any source
- Export the chat to Markdown or Word (.docx) with sources and tables
- Automatic fallback to the fast model if the large model hits a Groq rate limit
- Smart follow-ups: "what about its cost?" is rewritten into a standalone search query
- Numbered inline citations with file, page and similarity score
- Add web pages by URL (with SSRF protection for private/internal addresses)
- Supports PDF, DOCX, PPTX, CSV, TXT, Markdown and images (PNG/JPG)
- OCR for scanned PDFs and photos of documents (offline, CPU, no system install)
- Optional password gate for public deployments
- Limit a question to specific sources, or one-click summarize any source
- Relevance threshold so DocMind says "not found" instead of guessing
- Export the conversation as Markdown

- Persistent memory: FAISS index + metadata saved to `data/`, reloaded on startup
- Multi-file upload, add/remove documents on the fly
- Streaming answers with conversation memory
- Source citations with file name, page and similarity score
- Choice of Llama 3.3 70B or Llama 3.1 8B
- Adjustable retrieval size and temperature

## Run locally

```bash
git clone https://github.com/<your-username>/docmind-rag-assistant.git
cd docmind-rag-assistant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then add your key
streamlit run app.py
```

Get a free API key at [console.groq.com](https://console.groq.com). You can also paste it in the sidebar.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select the repo, branch `main`, file `app.py`.
3. Under **Advanced settings** pick **Python 3.11** (OCR libraries need 3.12 or older), then under **Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```
4. Click **Deploy**.

## Project structure

```
├── app.py              # Streamlit UI and chat logic
├── assets/logo.png     # App icon and chat avatar
├── export.py           # Word export of chats
├── rag.py              # Loading, OCR, chunking, embeddings, FAISS store
├── eval_retrieval.py   # Retrieval quality check (hit@k, MRR)
├── eval_example.json   # Sample test questions
├── packages.txt        # System libs for Streamlit Cloud (OCR needs libGL)
├── data/               # Auto-created: FAISS index + chunks (git-ignored)
├── requirements.txt
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
└── .env.example
```

## Languages

New workspaces can be **English** or **Multilingual**. Multilingual uses
`paraphrase-multilingual-MiniLM-L12-v2` (about 220 MB) with smaller chunks, and works for Urdu, Arabic, Hindi
and many other languages. Pashto support is limited. The language mode is fixed when a workspace is created,
because switching models would make the stored vectors incompatible. The reranker is English-only, so it is
skipped in Multilingual workspaces.

## Voice questions

Open **Ask by voice** in the sidebar, record your question and it is transcribed with Groq's
`whisper-large-v3-turbo` and sent as a normal question. The language is detected automatically.

## Measuring retrieval quality

`eval_retrieval.py` compares vector, hybrid and reranked search on your own documents:

```bash
python eval_retrieval.py --workspace default --questions eval_example.json --k 5
```

Write a few questions with the source file and/or a phrase the right passage contains (see `eval_example.json`).
The script prints hit@k and MRR for each mode so you can see what actually helps.

## Scanned PDFs and images (OCR)

DocMind detects pages with no extractable text and reads them with RapidOCR (ONNX, runs on CPU).
You can also upload PNG/JPG photos of documents. OCR is on by default and can be switched off in
Settings. Up to 40 scanned pages are processed per file. Works best with clear, upright scans in English.

## Privacy

A deployed app has **one shared knowledge base**: everyone who can open it sees the same documents.
Protect it by setting `APP_PASSWORD` in secrets and/or restricting viewers in your Streamlit app's
Sharing settings. Never commit `secrets.toml`.

## Design

DocMind is a single column with four pages, switched from the bar under the header:

- **Chat**: ask questions, see the passage behind every answer, click suggested follow-ups, export.
- **Library**: add files or a web page, see and remove sources.
- **Study tools**: summarize, compare two sources, or make quizzes and flashcards in one click.
- **Settings**: model, answer style, search options, OCR, API key.

The workspace picker and "New workspace" button stay at the top of every page. The look follows your
device's light or dark setting, uses one accent colour (deep teal), keeps controls at least 44 px tall and
shows a clear focus outline for keyboard use. Change the accent in `.streamlit/config.toml` (`primaryColor`)
and in the `--accent` CSS variables at the top of `app.py`.

## Notes

- Each workspace lives in `data/<workspace>/` (index, chat history, language mode).
- The index persists in `data/` locally. On Streamlit Community Cloud the disk is temporary, so the index resets when the app restarts or redeploys.
- The `data/` folder is git-ignored so your private documents are never pushed.

## License

MIT
