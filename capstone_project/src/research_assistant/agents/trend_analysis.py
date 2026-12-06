"""Trend Analysis Agent: a tool-using agent.

Claude is given three tools and decides which to call and with which arguments:
  * get_sector_trends     — pandas KPI calculator (growth momentum, margins, valuation, returns)
  * get_quarterly_series  — one KPI over 8 quarters for a sector
  * get_news_sentiment    — lexicon sentiment over the sector's retrieved news articles
It then writes the trend narrative from the tool results. Offline (or if the API fails) the same
tools are called in a fixed order and a template narrative is produced.
"""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

from ..config import SECTORS, settings
from ..llm import run_tools, to_json
from ..rag.store import VectorStore
from ..tools import kpi, sentiment

SYSTEM = (
    "You are the Trend Analysis Agent on an investment research team. Use the tools to get the data: "
    "call get_sector_trends for the sectors in scope, get_news_sentiment for each of those sectors, and "
    "get_quarterly_series when a specific metric needs a closer look. Then describe the trends: growth "
    "momentum, margin direction, valuation, returns, and whether news sentiment confirms or contradicts the "
    "numbers. Use ONLY numbers returned by the tools. Concise Markdown: one short paragraph per sector, then a "
    "'Cross-sector view' paragraph. The data is synthetic training data."
)

METRICS = ["revenue_growth_pct", "operating_margin_pct", "pe_ratio", "debt_to_equity", "sector_index", "quarterly_return_pct"]

TOOLS = [
    {
        "name": "get_sector_trends",
        "description": "Compute KPI trends for one or more sectors from the quarterly KPI table: average revenue "
                       "growth in the last 4 vs prior 4 quarters, momentum, latest operating margin and its change, "
                       "P/E, debt-to-equity, total and last-4-quarter returns, growth rank.",
        "input_schema": {
            "type": "object",
            "properties": {"sectors": {"type": "array", "items": {"type": "string", "enum": SECTORS},
                                       "description": "Sectors to analyse"}},
            "required": ["sectors"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_quarterly_series",
        "description": "Return one KPI for one sector for each of the 8 quarters (2025-Q1 to 2026-Q4).",
        "input_schema": {
            "type": "object",
            "properties": {"sector": {"type": "string", "enum": SECTORS},
                           "metric": {"type": "string", "enum": METRICS}},
            "required": ["sector", "metric"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_news_sentiment",
        "description": "Score the sentiment of recent financial news articles about a sector. Returns the average "
                       "score (-1 to 1), a label, positive/negative/neutral counts and example articles.",
        "input_schema": {
            "type": "object",
            "properties": {"sector": {"type": "string", "enum": SECTORS}},
            "required": ["sector"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


class TrendAnalysisAgent:
    name = "Trend Analysis Agent"

    def __init__(self, store: VectorStore):
        self.store = store

    # ---- tools ------------------------------------------------------------------------
    def _kpis(self) -> pd.DataFrame:
        if not settings.kpi_csv.exists():
            raise FileNotFoundError("KPI table not found — generate data first")
        return kpi.load_kpis(settings.kpi_csv)

    def tool_sector_trends(self, sectors: List[str]) -> pd.DataFrame:
        return kpi.sector_trends(self._kpis(), [s for s in sectors if s in SECTORS] or None)

    def tool_quarterly_series(self, sector: str, metric: str) -> Dict:
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric}")
        df = self._kpis()
        df = df[df.sector == sector].sort_values("quarter")
        return {"sector": sector, "metric": metric, "values": dict(zip(df.quarter, df[metric]))}

    def tool_news_sentiment(self, sector: str) -> Dict:
        hits = self.store.search(f"{sector} news results guidance shares analysts", k=12,
                                 sectors=[sector], doc_types=["news"])
        return sentiment.sector_sentiment(hits).get(sector, {"label": "n/a", "score": 0.0, "articles": 0})

    def _execute(self, name: str, args: Dict) -> str:
        if name == "get_sector_trends":
            return kpi.to_markdown(self.tool_sector_trends(args.get("sectors", [])))
        if name == "get_quarterly_series":
            return to_json(self.tool_quarterly_series(args["sector"], args["metric"]))
        if name == "get_news_sentiment":
            return to_json(self.tool_news_sentiment(args["sector"]))
        raise ValueError(f"unknown tool {name}")

    # ---- agent ------------------------------------------------------------------------
    def run(self, query: str, sectors: List[str]) -> Dict:
        sectors = sectors or list(SECTORS)
        # Deterministic tool results used for the UI table and the comparison table in the brief.
        trends = self.tool_sector_trends(sectors) if settings.kpi_csv.exists() else pd.DataFrame()
        sent = {s: v for s in sectors if (v := self.tool_news_sentiment(s)).get("articles")}
        table = kpi.comparison_table(trends, sent)

        prompt = f"Analyst request: {query}\nSectors in scope: {', '.join(sectors)}"
        result = run_tools(SYSTEM, prompt, TOOLS, self._execute, effort="medium", where=self.name)
        if result is not None and result.text:
            narrative, calls, mode = result.text, result.calls, "claude-tool-use"
        else:
            calls = [{"name": "get_sector_trends", "input": {"sectors": sectors},
                      "output": kpi.to_markdown(trends), "error": False}]
            calls += [{"name": "get_news_sentiment", "input": {"sector": s}, "output": to_json(v), "error": False}
                      for s, v in sent.items()]
            narrative, mode = self._offline(trends, sent), "offline-fixed-order"

        tool_output = "\n\n".join(f"▶ {c['name']}({to_json(c['input'])})\n{c['output']}" for c in calls)
        return {"agent": self.name, "narrative": narrative, "trends": trends, "sentiment": sent,
                "comparison": table, "tool_calls": calls, "tool_mode": mode, "tool_output": tool_output}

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
                conf = (f" News sentiment is {sv['label'].lower()} ({sv['score']:+.2f}), which "
                        f"{'confirms' if agrees else 'contradicts'} the KPI trend.")
            lines.append(
                f"**{r.sector}** — revenue growth averaged {r.avg_growth_recent_pct:.1f}% over the last 4 quarters "
                f"({r.growth_change_pp:+.1f} pp vs prior; {r.momentum.lower()}). Operating margin is "
                f"{r.margin_latest_pct:.1f}% ({r.margin_change_pp:+.1f} pp over the period), P/E {r.pe_latest:.1f}x, "
                f"last-4Q return {r.last4q_return_pct:.1f}%.{conf}"
            )
        top, bottom = trends.iloc[0], trends.iloc[-1]
        lines.append(f"**Cross-sector view** — {top.sector} leads on growth ({top.avg_growth_recent_pct:.1f}%), "
                     f"while {bottom.sector} trails ({bottom.avg_growth_recent_pct:.1f}%).")
        return "\n\n".join(lines)
