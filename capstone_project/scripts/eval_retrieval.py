"""Retrieval evaluation for target T2: is a relevant chunk in the top 5 for each test question?

    python scripts/eval_retrieval.py            # compares FAISS embeddings with the TF-IDF fallback
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_assistant.config import settings  # noqa: E402
from research_assistant.rag.store import VectorStore, load_chunks  # noqa: E402

# (question, substring expected in the source file name of at least one top-5 hit)
QUESTIONS = [
    ("What are the main risks for energy companies?", "energy_market_report"),
    ("Which risks does the healthcare sector face from drug pricing?", "healthcare_market_report"),
    ("How did technology operating margins change?", "technology_market_report"),
    ("What is the outlook for banks and insurers?", "financials_market_report"),
    ("Is consumer discretionary spending weakening?", "consumer_market_report"),
    ("Which technology company beat expectations?", "_technology_"),
    ("Did any energy company cut its guidance?", "_energy_"),
    ("News about payments companies and analyst upgrades", "_financials_"),
    ("Retail and apparel company results", "_consumer_"),
    ("Diagnostics or biologics company quarterly results", "_healthcare_"),
]


def evaluate(store: VectorStore, k: int = 5):
    rows = []
    for q, expected in QUESTIONS:
        hits = store.search(q, k=k)
        rank = next((i for i, h in enumerate(hits, 1) if expected in h["source"]), None)
        rows.append((q, expected, rank))
    return rows


def main() -> None:
    chunks = load_chunks(sorted(p for p in settings.raw_dir.rglob("*") if p.is_file()))
    results = {}
    for backend in ("faiss", "tfidf"):
        try:
            vs = VectorStore(backend=backend)
            vs.add(list(chunks))
        except Exception as e:
            print(f"{backend}: unavailable ({e})")
            continue
        rows = evaluate(vs)
        hit = sum(r[2] is not None for r in rows)
        mrr = sum(1 / r[2] for r in rows if r[2]) / len(rows)
        results[backend] = (hit, mrr)
        print(f"\n== {vs.backend_label} ==")
        for q, exp, rank in rows:
            print(f"  {'✓' if rank else '✗'} rank={rank or '-':<2} {q}")
        print(f"  Hit@5: {hit}/{len(rows)}   MRR: {mrr:.2f}")
    if "faiss" in results:
        print(f"\nTarget T2 (≥ 8/10 with embeddings): {'MET' if results['faiss'][0] >= 8 else 'NOT MET'}")


if __name__ == "__main__":
    main()
