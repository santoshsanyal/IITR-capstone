"""Trend Analysis Agent: runs the pandas KPI tool and the news-sentiment tool, then narrates trends."""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

from ..config import SECTORS, settings
from ..llm import complete
from ..rag.store import VectorStore
from ..tools import kpi, sentiment

SYSTEM = (
    "You are the Trend Analysis Agent. You receive tool outputs: a KPI trend table computed with pandas "
    "and per-sector news sentiment. Describe the trends: growth momentum, margin direction, valuation, "
    "returns and whether news sentiment confirms or contradicts the numbers. Use ONLY numbers from the "
    "tool outputs. Concise Markdown, one short paragraph per sector, then a 'Cross-sector view' paragraph."
)


class TrendAnalysisAgent:
    name = "Trend Analysis Agent"

    def __init__(self, store: VectorStore):
        self.store = store

    def run(self, query: str, sectors: List[str]) -> Dict:
        sectors = sectors or list(SECTORS)
        # Tool 1: KPI calculator
        trends = kpi.sector_trends(kpi.load_kpis(settings.kpi_csv), sectors) if settings.kpi_csv.exists() else pd.DataFrame()
        # Tool 2: sentiment over news for each sector
        news_hits = []
        for s in sectors:
            news_hits += self.store.search(f"{s} news results guidance shares analysts", k=12, sectors=[s], doc_types=["news"])
        sent = sentiment.sector_sentiment(news_hits)
        table = kpi.comparison_table(trends, sent)

        tool_output = (
            f"KPI trend table:\n{kpi.to_markdown(trends)}\n\n"
            "News sentiment by sector:\n" + "\n".join(
                f"- {s}: {v['label']} (score {v['score']:+.2f}; {v['positive']} pos / {v['negative']} neg / {v['neutral']} neutral of {v['articles']} articles)"
                for s, v in sent.items()
            )
        )
        narrative = complete(SYSTEM, f"Request: {query}\n\n{tool_output}", effort="medium")
        if narrative is None:
            narrative = self._offline(trends, sent)
        return {
            "agent": self.name,
            "narrative": narrative,
            "trends": trends,
            "sentiment": sent,
            "comparison": table,
            "tool_output": tool_output,
        }

    @staticmethod
    def _offline(trends, sent: Dict) -> str:
        if trends.empty:
            return "No KPI data available. Generate data first (scripts/generate_data.py)."
        lines = []
        for r in trends.itertuples():
            sv = sent.get(r.sector, {})
            conf = ""
            if sv:
                agrees = (sv["score"] > 0) == (r.growth_change_pp > 0)
                conf = f" News sentiment is {sv['label'].lower()} ({sv['score']:+.2f}), which {'confirms' if agrees else 'contradicts'} the KPI trend."
            lines.append(
                f"**{r.sector}** — revenue growth averaged {r.avg_growth_recent_pct:.1f}% over the last 4 quarters "
                f"({r.growth_change_pp:+.1f} pp vs prior; {r.momentum.lower()}). Operating margin is {r.margin_latest_pct:.1f}% "
                f"({r.margin_change_pp:+.1f} pp over the period), P/E {r.pe_latest:.1f}x, last-4Q return {r.last4q_return_pct:.1f}%.{conf}"
            )
        top, bottom = trends.iloc[0], trends.iloc[-1]
        lines.append(
            f"\n**Cross-sector view** — {top.sector} leads on growth ({top.avg_growth_recent_pct:.1f}%), "
            f"while {bottom.sector} trails ({bottom.avg_growth_recent_pct:.1f}%)."
        )
        return "\n\n".join(lines)
