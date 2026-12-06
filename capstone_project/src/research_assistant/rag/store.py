"""RAG store: document loading, chunking, embeddings and a FAISS vector index with metadata filtering.

Pipeline: PDF/TXT/MD → text (pypdf) → overlapping chunks with metadata (source, type, sector, date)
→ dense embeddings (BAAI/bge-small-en-v1.5 via fastembed, ONNX, CPU) → FAISS inner-product index
(cosine similarity on normalised vectors) → top-k retrieval with sector / document-type filters.

If the embedding model cannot be loaded (no internet on first start, missing package), the store falls
back to a TF-IDF index so the application keeps working; the active backend is shown in the UI.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import joblib
import numpy as np
from pypdf import PdfReader

from ..config import SECTORS, settings
from ..resilience import events, retry

log = logging.getLogger(__name__)
SUPPORTED = {".pdf", ".txt", ".md"}


@dataclass
class Chunk:
    text: str
    source: str
    doc_type: str  # "report" | "news" | "upload"
    sector: Optional[str] = None
    meta: Dict[str, str] = field(default_factory=dict)


# --------------------------------------------------------------------------- ingestion
def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def detect_sector(text: str, filename: str = "") -> Optional[str]:
    hay = f"{filename} {text[:1500]}".lower()
    m = re.search(r"sector:\s*(\w+)", hay)
    if m and m.group(1).capitalize() in SECTORS:
        return m.group(1).capitalize()
    counts = {s: hay.count(s.lower()) for s in SECTORS}
    best = max(counts, key=counts.get)
    return best if counts[best] else None


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        cut = text.rfind(". ", start + size // 2, end)  # prefer a sentence boundary
        if cut != -1 and end < len(text):
            end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def doc_type_for(path: Path) -> str:
    parts = {p.lower() for p in path.parts}
    if "news" in parts or path.name.startswith("news_"):
        return "news"
    if "reports" in parts or "report" in path.name.lower():
        return "report"
    return "upload"


def load_chunks(paths: Iterable[Path]) -> List[Chunk]:
    out: List[Chunk] = []
    for p in paths:
        if p.suffix.lower() not in SUPPORTED:
            continue
        try:
            text = read_document(p)
        except Exception as e:  # corrupt / encrypted file: skip it, keep the rest
            events.add(f"Ingestion: skipped {p.name} ({e.__class__.__name__}: {e}).")
            continue
        if not text.strip():
            events.add(f"Ingestion: {p.name} has no extractable text (scanned PDF?) — skipped.")
            continue
        sector = detect_sector(text, p.name)
        dtype = doc_type_for(p)
        date_m = re.search(r"(\d{4}-\d{2}-\d{2})", p.name)
        meta = {"date": date_m.group(1)} if date_m else {}
        for c in chunk_text(text):
            out.append(Chunk(text=c, source=p.name, doc_type=dtype, sector=sector, meta=meta))
    return out


# --------------------------------------------------------------------------- embeddings
_model = None
_model_lock = threading.Lock()


@retry(attempts=3, base_delay=1.0)
def _load_embedder():
    from fastembed import TextEmbedding

    settings.model_cache_dir.mkdir(parents=True, exist_ok=True)
    return TextEmbedding(settings.embedding_model, cache_dir=str(settings.model_cache_dir))


def get_embedder():
    global _model
    with _model_lock:
        if _model is None:
            _model = _load_embedder()
    return _model


def embed(texts: List[str], query: bool = False) -> np.ndarray:
    model = get_embedder()
    vecs = list(model.query_embed(texts) if query else model.passage_embed(texts))
    arr = np.asarray(vecs, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-12, None)


def _resolve_backend() -> str:
    if settings.embedding_backend == "tfidf":
        return "tfidf"
    try:
        import faiss  # noqa: F401

        get_embedder()
        return "faiss"
    except Exception as e:
        if settings.embedding_backend == "faiss":
            raise
        events.add(f"RAG: embedding model unavailable ({e.__class__.__name__}) — using TF-IDF retrieval.")
        return "tfidf"


# --------------------------------------------------------------------------- vector store
class VectorStore:
    """Vector index over chunks. Callers only use ``add``, ``search``, ``sources`` and ``len``."""

    def __init__(self, backend: Optional[str] = None) -> None:
        self.chunks: List[Chunk] = []
        self.backend = backend or _resolve_backend()
        self.index = None  # faiss.IndexFlatIP
        self.vectorizer = None  # TF-IDF fallback
        self.matrix = None

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def backend_label(self) -> str:
        if self.backend == "faiss":
            return f"FAISS + {settings.embedding_model} embeddings"
        return "TF-IDF (fallback)"

    def add(self, chunks: List[Chunk]) -> None:
        self.chunks.extend(chunks)
        self._fit()

    def _fit(self, vectors: Optional[np.ndarray] = None) -> None:
        if not self.chunks:
            return
        if self.backend == "faiss":
            import faiss

            vecs = vectors if vectors is not None else embed([c.text for c in self.chunks])
            self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def _scores(self, query: str) -> np.ndarray:
        if self.backend == "faiss":
            q = embed([query], query=True)
            scores, ids = self.index.search(q, len(self.chunks))
            out = np.full(len(self.chunks), -1.0, dtype="float32")
            out[ids[0]] = scores[0]
            return out
        from sklearn.metrics.pairwise import cosine_similarity

        return cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()

    def search(self, query: str, k: int = 6, sectors: Optional[List[str]] = None,
               doc_types: Optional[List[str]] = None, min_score: float = 0.0) -> List[Dict]:
        if not self.chunks or (self.index is None and self.vectorizer is None):
            return []
        scores = self._scores(query)
        results = []
        for i in np.argsort(-scores):
            c = self.chunks[i]
            if scores[i] <= min_score:
                break
            if sectors and c.sector and c.sector not in sectors:
                continue
            if doc_types and c.doc_type not in doc_types:
                continue
            results.append({"score": float(scores[i]), "text": c.text, "source": c.source,
                            "doc_type": c.doc_type, "sector": c.sector, **c.meta})
            if len(results) >= k:
                break
        return results

    def sources(self) -> List[str]:
        return sorted({c.source for c in self.chunks})

    # ---- persistence
    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.chunks, index_dir / "chunks.joblib")
        meta = {"backend": self.backend, "model": settings.embedding_model, "count": len(self.chunks)}
        if self.backend == "faiss" and self.index is not None:
            import faiss

            faiss.write_index(self.index, str(index_dir / "faiss.index"))
        (index_dir / "meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, index_dir: Path) -> "VectorStore":
        vs = cls()
        f = index_dir / "chunks.joblib"
        if not f.exists():
            return vs
        vs.chunks = joblib.load(f)
        meta_f, idx_f = index_dir / "meta.json", index_dir / "faiss.index"
        meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
        if (vs.backend == "faiss" and idx_f.exists() and meta.get("model") == settings.embedding_model
                and meta.get("count") == len(vs.chunks)):
            import faiss

            vs.index = faiss.read_index(str(idx_f))  # reuse stored vectors, no re-embedding
        else:
            vs._fit()
        return vs


def build_index(raw_dir: Path, index_dir: Optional[Path] = None) -> VectorStore:
    paths = sorted(p for p in raw_dir.rglob("*") if p.is_file())
    vs = VectorStore()
    vs.add(load_chunks(paths))
    if index_dir is not None:
        vs.save(index_dir)
    return vs


def format_context(hits: List[Dict]) -> str:
    return "\n\n".join(
        f"[{i}] (source: {h['source']}, type: {h['doc_type']}, sector: {h.get('sector') or 'n/a'})\n{h['text']}"
        for i, h in enumerate(hits, 1)
    )
