"""Document loading, chunking and a TF-IDF vector store with metadata filtering."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import joblib
import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..config import SECTORS

SUPPORTED = {".pdf", ".txt", ".md"}


@dataclass
class Chunk:
    text: str
    source: str
    doc_type: str  # "report" | "news" | "upload"
    sector: Optional[str] = None
    meta: Dict[str, str] = field(default_factory=dict)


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
        # try to end on a sentence boundary
        cut = text.rfind(". ", start + size // 2, end)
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
        text = read_document(p)
        sector = detect_sector(text, p.name)
        dtype = doc_type_for(p)
        date_m = re.search(r"(\d{4}-\d{2}-\d{2})", p.name)
        meta = {"date": date_m.group(1)} if date_m else {}
        for c in chunk_text(text):
            out.append(Chunk(text=c, source=p.name, doc_type=dtype, sector=sector, meta=meta))
    return out


class VectorStore:
    """In-memory TF-IDF index. Small, dependency-light and good enough for a few thousand chunks.

    Swap for embeddings + FAISS/OpenSearch later without changing the agent code:
    only ``add``/``search`` are used by callers.
    """

    def __init__(self) -> None:
        self.chunks: List[Chunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix = None

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: List[Chunk]) -> None:
        self.chunks.extend(chunks)
        self._fit()

    def _fit(self) -> None:
        if not self.chunks:
            return
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def search(
        self,
        query: str,
        k: int = 6,
        sectors: Optional[List[str]] = None,
        doc_types: Optional[List[str]] = None,
    ) -> List[Dict]:
        if not self.chunks or self.vectorizer is None:
            return []
        q = self.vectorizer.transform([query])
        scores = cosine_similarity(q, self.matrix).ravel()
        order = np.argsort(-scores)
        results = []
        for i in order:
            c = self.chunks[i]
            if sectors and c.sector and c.sector not in sectors:
                continue
            if doc_types and c.doc_type not in doc_types:
                continue
            if scores[i] <= 0:
                break
            results.append({"score": float(scores[i]), "text": c.text, "source": c.source,
                            "doc_type": c.doc_type, "sector": c.sector, **c.meta})
            if len(results) >= k:
                break
        return results

    def sources(self) -> List[str]:
        return sorted({c.source for c in self.chunks})

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.chunks, index_dir / "chunks.joblib")

    @classmethod
    def load(cls, index_dir: Path) -> "VectorStore":
        vs = cls()
        f = index_dir / "chunks.joblib"
        if f.exists():
            vs.chunks = joblib.load(f)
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
