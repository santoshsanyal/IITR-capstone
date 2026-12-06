"""Router Agent: decides between a quick RAG answer and the full parallel research workflow."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import List

from ..config import SECTORS
from ..llm import complete

RESEARCH_HINTS = (
    "compare", "comparison", "versus", " vs", "trend", "outlook", "brief", "report on", "analy",
    "invest", "recommend", "insight", "which sector", "best sector", "overweight", "allocate", "deep dive",
)

SYSTEM = (
    "You route questions for an investment research assistant. Reply with JSON only: "
    '{"route": "simple_qa" | "research", "sectors": [..], "reason": "..."}. '
    "Use 'research' for requests that need multi-source analysis, trends, comparisons or investment "
    "insights; use 'simple_qa' for a single factual lookup or a follow-up question. "
    f"Allowed sectors: {SECTORS}. Use an empty list when no sector is named; that means all sectors."
)


@dataclass
class RouteDecision:
    route: str  # "simple_qa" | "research"
    sectors: List[str] = field(default_factory=list)
    reason: str = ""


def _sectors_in(text: str) -> List[str]:
    t = text.lower()
    aliases = {"tech": "Technology", "bank": "Financials", "financial": "Financials", "oil": "Energy",
               "retail": "Consumer", "pharma": "Healthcare", "health": "Healthcare"}
    found = [s for s in SECTORS if s.lower() in t]
    found += [v for k, v in aliases.items() if k in t and v not in found]
    return found


class RouterAgent:
    name = "Router Agent"

    def route(self, query: str) -> RouteDecision:
        heuristic = self._heuristic(query)
        raw = complete(SYSTEM, query, effort="low", max_tokens=2000, where=self.name)
        if raw:
            m = re.search(r"\{.*\}", raw, re.S)
            try:
                data = json.loads(m.group(0)) if m else {}
                route = data.get("route")
                if route in ("simple_qa", "research"):
                    sectors = [s for s in data.get("sectors", []) if s in SECTORS] or heuristic.sectors
                    return RouteDecision(route, sectors, data.get("reason", "LLM routing"))
            except (json.JSONDecodeError, AttributeError):
                pass
        return heuristic

    @staticmethod
    def _heuristic(query: str) -> RouteDecision:
        q = f" {query.lower()}"
        sectors = _sectors_in(query)
        if any(h in q for h in RESEARCH_HINTS) or len(sectors) >= 2:
            return RouteDecision("research", sectors, "keyword match: analysis/comparison request")
        return RouteDecision("simple_qa", sectors, "keyword match: factual question")
