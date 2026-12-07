"""Core RAG logic: loading (files + URLs), chunking, embeddings, hybrid FAISS search."""
import csv
import io
import ipaddress
import json
import math
import re
import shutil
import socket
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urljoin, urlparse

import faiss
import numpy as np
import requests
from bs4 import BeautifulSoup
from docx import Document
from fastembed import TextEmbedding
from pptx import Presentation
from pypdf import PdfReader

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small, fast, runs on CPU (ONNX)
SUPPORTED = ("pdf", "docx", "pptx", "txt", "md", "csv", "png", "jpg", "jpeg")
IMAGE_EXTS = ("png", "jpg", "jpeg")
MAX_OCR_PAGES = 40  # per file, keeps indexing time reasonable
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # small cross-encoder (~80 MB, CPU)
DATA_ROOT = Path("data")


@dataclass
class Chunk:
    text: str
    source: str
    page: int | None = None


# ---------------------------------------------------------------- OCR
_ocr_engine = None


def ocr_available() -> bool:
    """True if the optional OCR libraries are installed."""
    try:
        import pypdfium2  # noqa: F401
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def ocr_image(arr: np.ndarray) -> str:
    """Run OCR on a BGR/RGB numpy image and return the text in reading order."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    result, _ = _ocr_engine(arr)
    return "\n".join(r[1] for r in result) if result else ""


# ---------------------------------------------------------------- loading
def load_file(
    name: str, data: bytes, ocr: bool = False, stats: dict | None = None
) -> list[tuple[str, int | None]]:
    """Return a list of (text, page_or_slide_number) for an uploaded file.
    With ocr=True, scanned PDF pages and images are read with OCR.
    `stats["ocr_pages"]` is filled with the number of pages that needed OCR."""
    ext = name.lower().rsplit(".", 1)[-1]
    if stats is not None:
        stats["ocr_pages"] = 0
    if ext in IMAGE_EXTS:
        if not ocr:
            raise ValueError("Turn on OCR in Settings to index images.")
        from PIL import Image

        arr = np.array(Image.open(io.BytesIO(data)).convert("RGB"))[:, :, ::-1]
        if stats is not None:
            stats["ocr_pages"] = 1
        return [(ocr_image(arr), None)]
    if ext == "pdf":
        reader = PdfReader(io.BytesIO(data))
        pages, budget, pdf_doc = [], MAX_OCR_PAGES, None
        for i, p in enumerate(reader.pages):
            text = p.extract_text() or ""
            if ocr and len(text.strip()) < 30 and budget > 0:  # looks like a scanned page
                try:
                    import pypdfium2 as pdfium

                    if pdf_doc is None:
                        pdf_doc = pdfium.PdfDocument(data)
                    text = ocr_image(pdf_doc[i].render(scale=2).to_numpy())
                    budget -= 1
                    if stats is not None:
                        stats["ocr_pages"] += 1
                except Exception:
                    pass
            pages.append((text, i + 1))
        return pages
    if ext == "docx":
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return [("\n\n".join(p for p in parts if p.strip()), None)]
    if ext == "pptx":
        prs = Presentation(io.BytesIO(data))
        pages = []
        for i, slide in enumerate(prs.slides, 1):
            texts = [
                "".join(r.text for r in p.runs)
                for sh in slide.shapes
                if sh.has_text_frame
                for p in sh.text_frame.paragraphs
            ]
            pages.append(("\n\n".join(t for t in texts if t), i))
        return pages
    if ext == "csv":
        text = data.decode("utf-8", errors="ignore")
        rows = [" | ".join(r) for r in csv.reader(io.StringIO(text))]
        return [("\n\n".join(rows), None)]
    if ext in ("txt", "md"):
        return [(data.decode("utf-8", errors="ignore"), None)]
    raise ValueError(f"Unsupported file type: .{ext}")


def _check_url(url: str) -> None:
    """Block non-http(s) URLs and private/internal addresses (SSRF protection)."""
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ValueError("Please enter a valid http(s) URL.")
    port = p.port or (443 if p.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(p.hostname, port)
    except socket.gaierror:
        raise ValueError("Could not resolve that address.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast):
            raise ValueError("That address is not allowed.")


def html_to_text(raw: bytes) -> tuple[str, str]:
    soup = BeautifulSoup(raw, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for t in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        t.decompose()
    text = re.sub(r"\n\s*\n+", "\n\n", soup.get_text("\n"))
    return title, text.strip()


def fetch_url(url: str) -> tuple[str, str]:
    """Download a web page and return (title, clean_text)."""
    headers = {"User-Agent": "DocMind/1.0 (+personal RAG assistant)"}
    for _ in range(4):  # follow a few redirects, re-checking every hop
        _check_url(url)
        r = requests.get(url, timeout=15, headers=headers, stream=True, allow_redirects=False)
        if r.is_redirect and r.headers.get("location"):
            url = urljoin(url, r.headers["location"])
            continue
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if "html" not in ctype and "text" not in ctype:
            raise ValueError("Only web pages and plain text are supported.")
        raw = r.raw.read(5_000_000, decode_content=True)
        return html_to_text(raw)
    raise ValueError("Too many redirects.")


# ---------------------------------------------------------------- chunking
def _window(text: str, size: int, overlap: int) -> list[str]:
    """Hard split on whitespace (fallback for very long unbroken text)."""
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + size // 2:
                end = space
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


def _split_units(text: str, size: int) -> list[str]:
    """Break text into paragraph / sentence units no longer than `size`."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        if len(para) <= size:
            units.append(para)
            continue
        for sent in re.split(r"(?<=[.!?۔؟])\s+", para):
            if len(sent) <= size:
                units.append(sent)
            else:
                units.extend(_window(sent, size, 0))
    return units


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    """Structure-aware chunking: keeps paragraphs and sentences together, packs them up
    to `size` characters, and repeats the last ~`overlap` characters in the next chunk."""
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for unit in _split_units(text, size):
        if cur and cur_len + len(unit) + 1 > size:
            chunks.append(" ".join(cur))
            keep, kept = [], 0
            for u in reversed(cur):
                if kept + len(u) > overlap:
                    break
                keep.insert(0, u)
                kept += len(u) + 1
            cur, cur_len = keep, kept
        cur.append(unit)
        cur_len += len(unit) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


# ---------------------------------------------------------------- BM25
def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25:
    """Tiny BM25 implementation for keyword matching (complements vector search)."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(_tokenize(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avgdl = (sum(self.len) / len(docs)) if docs else 0.0
        df: Counter = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tf), dtype="float32")
        for w in set(_tokenize(query)):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, t in enumerate(self.tf):
                f = t.get(w, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)
                    out[i] += idf * f * (self.k1 + 1) / denom
        return out


# ---------------------------------------------------------------- workspaces
def safe_name(name: str) -> str:
    """Make a workspace name safe to use as a folder name."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\- ]", "", name)).strip()[:40]


def list_workspaces(root: Path = DATA_ROOT) -> list[str]:
    """Each workspace is its own folder (own documents, own FAISS index)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    legacy = [root / "index.faiss", root / "chunks.json"]  # pre-workspace layout
    if legacy[0].exists() and not (root / "default").exists():
        (root / "default").mkdir()
        for f in legacy:
            if f.exists():
                shutil.move(str(f), str(root / "default" / f.name))
    names = {p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")}
    return sorted(names | {"default"}, key=lambda n: (n != "default", n.lower()))


# ---------------------------------------------------------------- language profiles
# The multilingual model only reads ~128 tokens per passage, so it needs smaller chunks.
EMBED_PROFILES = {
    "English": {"model": EMBED_MODEL, "chunk": 900, "overlap": 150, "rerank": True},
    "Multilingual": {
        "model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "chunk": 450,
        "overlap": 80,
        "rerank": False,  # the bundled reranker is English-only
    },
}


def read_profile(ws_dir: Path) -> str:
    try:
        name = json.loads((Path(ws_dir) / "config.json").read_text(encoding="utf-8"))["profile"]
        return name if name in EMBED_PROFILES else "English"
    except Exception:
        return "English"


def write_profile(ws_dir: Path, profile: str) -> None:
    ws_dir = Path(ws_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "config.json").write_text(json.dumps({"profile": profile}), encoding="utf-8")


# ---------------------------------------------------------------- display helpers
_STOP = {"what", "when", "which", "where", "there", "about", "this", "that", "with",
         "from", "have", "does", "your", "were", "will", "would", "could", "should",
         "the", "and", "for", "are", "was", "who", "how", "why", "you", "can", "did",
         "has", "had", "not", "but", "its", "our", "any", "may"}


def snippet(text: str, query: str | None, width: int = 350) -> str:
    """Preview of a passage centred on the first query match, with matches in bold."""
    terms = [
        t for t in dict.fromkeys(re.findall(r"\w+", (query or "").lower()))
        if len(t) >= 3 and t not in _STOP
    ]
    pattern = "|".join(map(re.escape, terms))
    start = 0
    if terms:
        m = re.search(pattern, text, re.I)
        if m:
            start = max(0, m.start() - 100)
            nxt = text.find(" ", start)
            if start and 0 <= nxt < start + 40:
                start = nxt + 1
    piece = text[start:start + width]
    if terms:
        piece = re.sub(rf"\b({pattern})\b", r"**\1**", piece, flags=re.I)
    return ("…" if start else "") + piece + ("…" if start + width < len(text) else "")


def transcribe(client, audio_bytes: bytes) -> str:
    """Speech to text with Groq's Whisper (auto-detects the language)."""
    r = client.audio.transcriptions.create(
        file=("voice.wav", audio_bytes), model="whisper-large-v3-turbo"
    )
    return (r if isinstance(r, str) else getattr(r, "text", "")).strip()


# ---------------------------------------------------------------- reranking
_reranker = None
_rerank_failed = False


def rerank(query: str, hits: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
    """Re-order candidate passages with a cross-encoder (reads query + passage together).
    Falls back to the original order if the model cannot be loaded."""
    global _reranker, _rerank_failed
    if len(hits) < 2 or _rerank_failed:
        return hits
    try:
        if _reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            _reranker = TextCrossEncoder(model_name=RERANK_MODEL)
        scores = list(_reranker.rerank(query, [c.text for c, _ in hits]))
        order = np.argsort(scores)[::-1]
        return [hits[int(i)] for i in order]
    except Exception:
        _rerank_failed = True
        return hits


# ---------------------------------------------------------------- store
class VectorStore:
    """FAISS-backed vector store that persists to disk (index + chunk metadata)."""

    def __init__(
        self,
        embedder: TextEmbedding,
        persist_dir: str = "data",
        chunk_size: int = 900,
        overlap: int = 150,
    ):
        self.embedder = embedder
        self.chunk_size, self.overlap = chunk_size, overlap
        self.last_ocr_pages = 0
        self.dir = Path(persist_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.faiss"
        self.meta_path = self.dir / "chunks.json"
        self.chunks: list[Chunk] = []
        self.index: faiss.IndexFlatIP | None = None
        self._bm25: BM25 | None = None
        self._load()

    # ---------- persistence ----------
    def _load(self) -> None:
        if self.index_path.exists() and self.meta_path.exists():
            try:
                self.index = faiss.read_index(str(self.index_path))
                raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.chunks = [Chunk(**c) for c in raw]
                if self.index.ntotal != len(self.chunks):
                    raise ValueError("index/metadata mismatch")
            except Exception:
                self.index, self.chunks = None, []

    def _save(self) -> None:
        self._bm25 = None
        if self.index is None or not self.chunks:
            self.index_path.unlink(missing_ok=True)
            self.meta_path.unlink(missing_ok=True)
        else:
            faiss.write_index(self.index, str(self.index_path))
            self.meta_path.write_text(
                json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False),
                encoding="utf-8",
            )

    # ---------- operations ----------
    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    @staticmethod
    def _normalize(vecs: np.ndarray) -> np.ndarray:
        vecs = np.asarray(vecs, dtype="float32")
        faiss.normalize_L2(vecs)
        return vecs

    def _add_pages(self, name: str, pages: list[tuple[str, int | None]]) -> int:
        new_chunks = [
            Chunk(piece, name, page)
            for text, page in pages
            for piece in chunk_text(text, self.chunk_size, self.overlap)
        ]
        if not new_chunks:
            return 0
        vecs = self._normalize(
            np.array(list(self.embedder.passage_embed([c.text for c in new_chunks])))
        )
        if self.index is None:
            self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self.chunks.extend(new_chunks)
        self._save()
        return len(new_chunks)

    def add_file(self, name: str, data: bytes, ocr: bool = False) -> int:
        stats: dict = {}
        pages = load_file(name, data, ocr=ocr, stats=stats)
        self.last_ocr_pages = stats.get("ocr_pages", 0)
        return self._add_pages(name, pages)

    def add_text(self, name: str, text: str) -> int:
        return self._add_pages(name, [(text, None)])

    def remove_source(self, name: str) -> None:
        if self.index is None:
            return
        keep = [i for i, c in enumerate(self.chunks) if c.source != name]
        if not keep:
            self.clear()
            return
        all_vecs = self.index.reconstruct_n(0, self.index.ntotal)
        self.index = faiss.IndexFlatIP(all_vecs.shape[1])
        self.index.add(all_vecs[keep])
        self.chunks = [self.chunks[i] for i in keep]
        self._save()

    def clear(self) -> None:
        self.chunks, self.index = [], None
        self._save()

    def sample_chunks(self, source: str, n: int = 12) -> list[Chunk]:
        """Evenly spaced chunks from one source (used for summaries)."""
        own = [c for c in self.chunks if c.source == source]
        if len(own) <= n:
            return own
        step = len(own) / n
        return [own[int(i * step)] for i in range(n)]

    def search(
        self,
        query: str,
        k: int = 4,
        hybrid: bool = True,
        sources: list[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Top-k (chunk, cosine). Hybrid = vector + BM25 fused with RRF.
        `sources` limits the search to specific documents."""
        if self.index is None or not self.chunks:
            return []
        n = len(self.chunks)
        allowed = (
            np.array([c.source in sources for c in self.chunks]) if sources else np.ones(n, bool)
        )
        q = self._normalize(np.array(list(self.embedder.query_embed(query))))[0]
        cosine = self.index.reconstruct_n(0, n) @ q
        masked = np.where(allowed, cosine, -np.inf)
        vec_rank = [int(i) for i in np.argsort(-masked) if allowed[i]]

        if not hybrid:
            top = vec_rank[:k]
        else:
            if self._bm25 is None:
                self._bm25 = BM25([c.text for c in self.chunks])
            kw = np.where(allowed, self._bm25.scores(query), 0)
            kw_rank = [int(i) for i in np.argsort(-kw) if kw[i] > 0]
            fused: dict[int, float] = {}
            for rank, i in enumerate(vec_rank[:20]):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank)
            for rank, i in enumerate(kw_rank[:20]):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank)
            top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [(self.chunks[i], float(cosine[i])) for i in top]
