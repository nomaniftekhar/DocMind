"""Core RAG logic: file loading, chunking, embeddings, vector search."""
import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np
from docx import Document
from fastembed import TextEmbedding
from pypdf import PdfReader

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small, fast, runs on CPU (ONNX)
SUPPORTED = ("pdf", "docx", "txt", "md")


@dataclass
class Chunk:
    text: str
    source: str
    page: int | None = None


def load_file(name: str, data: bytes) -> list[tuple[str, int | None]]:
    """Return a list of (text, page_number) for an uploaded file."""
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        reader = PdfReader(io.BytesIO(data))
        return [(p.extract_text() or "", i + 1) for i, p in enumerate(reader.pages)]
    if ext == "docx":
        doc = Document(io.BytesIO(data))
        return [("\n".join(p.text for p in doc.paragraphs), None)]
    if ext in ("txt", "md"):
        return [(data.decode("utf-8", errors="ignore"), None)]
    raise ValueError(f"Unsupported file type: .{ext}")


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    """Sliding-window chunking that snaps to whitespace."""
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + size // 2:
                end = space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


class VectorStore:
    """FAISS-backed vector store that persists to disk (index + chunk metadata)."""

    def __init__(self, embedder: TextEmbedding, persist_dir: str = "data"):
        self.embedder = embedder
        self.dir = Path(persist_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.faiss"
        self.meta_path = self.dir / "chunks.json"
        self.chunks: list[Chunk] = []
        self.index: faiss.IndexFlatIP | None = None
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
        if self.index is None or not self.chunks:
            self.index_path.unlink(missing_ok=True)
            self.meta_path.unlink(missing_ok=True)
            return
        faiss.write_index(self.index, str(self.index_path))
        self.meta_path.write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False),
            encoding="utf-8",
        )

    # ---------- operations ----------
    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def _normalize(self, vecs: np.ndarray) -> np.ndarray:
        vecs = np.asarray(vecs, dtype="float32")
        faiss.normalize_L2(vecs)
        return vecs

    def add_file(self, name: str, data: bytes) -> int:
        new_chunks: list[Chunk] = []
        for text, page in load_file(name, data):
            for piece in chunk_text(text):
                new_chunks.append(Chunk(piece, name, page))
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

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if self.index is None or not self.chunks:
            return []
        q = self._normalize(np.array(list(self.embedder.query_embed(query))))
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
