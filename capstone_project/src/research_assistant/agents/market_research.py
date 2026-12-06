"""Market Research Agent: multi-query RAG over market reports and news, returns cited findings."""
from __future__ import annotations

from typing import Dict, List

from ..config import SECTORS, settings
from ..llm import complete
from ..rag.store import VectorStore, format_context

SYSTEM = (
    "You are the Market Research Agent on an investment research team. From the numbered excerpts of "
    "market reports and news, extract the key findings relevant to the request: drivers, company "
    "developments, risks and analyst stances, per sector. Cite every finding like [3]. Do not invent "
    "numbers that are not in the excerpts. Output concise Markdown with one '### <Sector>' section per "
    "sector, 3-5 bullets each. The data is synthetic training data."
)


class MarketResearchAgent:
    name = "Market Research Agent"

    def __init__(self, store: VectorStore):
        self.store = store

    def _queries(self, query: str, sectors: List[str]) -> List[tuple]:
        qs = [(query, None)]
        for s in sectors:
            qs += [
                (f"{s} sector executive summary stance outlook", "report"),
                (f"{s} key drivers risks", "report"),
                (f"{s} news guidance analysts shares", "news"),
            ]
        return qs

    def run(self, query: str, sectors: List[str]) -> Dict:
        sectors = sectors or list(SECTORS)
        hits, seen = [], set()
        per_query_k = max(2, settings.top_k // 2)
        for q, dtype in self._queries(query, sectors):
            for h in self.store.search(q, k=per_query_k, sectors=sectors, doc_types=[dtype] if dtype else None):
                key = (h["source"], h["text"][:80])
                if key not in seen:
                    seen.add(key)
                    hits.append(h)
        hits = hits[: 6 * len(sectors) + 4]
        prompt = f"Request: {query}\nSectors: {', '.join(sectors)}\n\nExcerpts:\n{format_context(hits)}"
        findings = complete(SYSTEM, prompt, effort="medium", where=self.name)
        if findings is None:
            findings = self._offline(sectors, hits)
        return {"agent": self.name, "findings": findings, "sources": hits}

    @staticmethod
    def _offline(sectors: List[str], hits: List[Dict]) -> str:
        out = []
        for s in sectors:
            sec_hits = [(i, h) for i, h in enumerate(hits, 1) if h.get("sector") == s][:4]
            out.append(f"### {s}")
            if not sec_hits:
                out.append("- No relevant documents found.")
            for i, h in sec_hits:
                text = h["text"].replace("Synthetic Market Wire — fictional news for training", "").strip()
                first_sentences = ". ".join(text.split(". ")[:2]).strip()
                if len(first_sentences) > 300:
                    first_sentences = first_sentences[:300].rsplit(" ", 1)[0] + "…"
                out.append(f"- {first_sentences} [{i}]")
            out.append("")
        return "\n".join(out)
