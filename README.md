# 🧠 Personal RAG Assistant

Chat with your own documents (PDF, DOCX, TXT, MD) using **Retrieval-Augmented Generation**.
Built with **Groq** (fast Llama 3 inference) and **Streamlit**.

## How it works

1. **Upload** documents → text is extracted and split into overlapping chunks.
2. **Embed** chunks locally with `BAAI/bge-small-en-v1.5` (FastEmbed, CPU, no torch needed).
3. **Store & retrieve** vectors in a persistent **FAISS** index (saved to `data/`) and fetch the top-k most similar chunks (cosine similarity).
4. **Generate** a grounded answer with Groq's Llama models, streamed live, with sources shown.

```
Documents → Chunking → Embeddings → Vector search → Groq LLM → Answer + sources
```

## Features

- Persistent memory: FAISS index + metadata saved to `data/`, reloaded on startup
- Multi-file upload, add/remove documents on the fly
- Streaming answers with conversation memory
- Source citations with file name, page and similarity score
- Choice of Llama 3.3 70B or Llama 3.1 8B
- Adjustable retrieval size and temperature

## Run locally

```bash
git clone https://github.com/<your-username>/personal-rag-assistant.git
cd personal-rag-assistant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then add your key
streamlit run app.py
```

Get a free API key at [console.groq.com](https://console.groq.com). You can also paste it in the sidebar.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select the repo, branch `main`, file `app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```
4. Click **Deploy**.

## Project structure

```
├── app.py              # Streamlit UI and chat logic
├── rag.py              # Loading, chunking, embeddings, FAISS store
├── data/               # Auto-created: FAISS index + chunks (git-ignored)
├── requirements.txt
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
└── .env.example
```

## Notes

- The index persists in `data/` locally. On Streamlit Community Cloud the disk is ephemeral, so it resets when the app restarts or redeploys.
- The `data/` folder is git-ignored so your private documents are never pushed.
- Scanned PDFs (images only) have no extractable text and need OCR first.

## License

MIT
