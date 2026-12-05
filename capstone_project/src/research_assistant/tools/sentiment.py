"""Lexicon-based financial news sentiment (no model download needed)."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, Iterable, List

POSITIVE = {
    "beat", "beats", "ahead", "record", "raise", "raised", "raises", "upgrade", "upgraded", "upgrades",
    "strong", "robust", "rally", "gain", "gained", "expand", "expanded", "expands", "wins",
    "upbeat", "resilient", "healthy", "improving", "outperform", "accelerates", "welcomed",
}
NEGATIVE = {
    "miss", "misses", "below", "cut", "cuts", "lowered", "downgrade", "downgraded", "weak", "slump",
    "fell", "falling", "decline", "declined", "pressure", "probe", "risk", "warns", "slowing", "worried",
    "uncertainty", "cautious", "disruption", "slump", "losses", "lag", "lags",
}
_WORD = re.compile(r"[a-z]+")


def score_text(text: str) -> float:
    """Return a score in [-1, 1]."""
    words = _WORD.findall(text.lower())
    pos = sum(w in POSITIVE for w in words)
    neg = sum(w in NEGATIVE for w in words)
    return 0.0 if pos + neg == 0 else round((pos - neg) / (pos + neg), 3)


def label(score: float) -> str:
    return "Positive" if score > 0.15 else ("Negative" if score < -0.15 else "Neutral")


def sector_sentiment(news_hits: Iterable[Dict]) -> Dict[str, Dict]:
    """Aggregate per-sector sentiment from retrieved news chunks (dicts with text/sector/source)."""
    by_sector: Dict[str, List[float]] = defaultdict(list)
    headlines: Dict[str, List[str]] = defaultdict(list)
    seen = set()
    for h in news_hits:
        if h.get("doc_type") != "news" or not h.get("sector") or h["source"] in seen:
            continue
        seen.add(h["source"])
        s = score_text(h["text"])
        by_sector[h["sector"]].append(s)
        headlines[h["sector"]].append(f"{h['source']} ({label(s)}, {s:+.2f})")
    out = {}
    for sector, scores in by_sector.items():
        avg = sum(scores) / len(scores)
        pos = sum(s > 0.15 for s in scores)
        neg = sum(s < -0.15 for s in scores)
        out[sector] = {
            "score": round(avg, 3), "label": label(avg), "articles": len(scores),
            "positive": pos, "negative": neg, "neutral": len(scores) - pos - neg,
            "examples": headlines[sector][:4],
        }
    return out
