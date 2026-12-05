"""pandas-based KPI calculator used by the Trend Analysis Agent."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def load_kpis(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def sector_trends(df: pd.DataFrame, sectors: Optional[List[str]] = None) -> pd.DataFrame:
    """One row per sector: recent vs prior growth, margin change, valuation, return, momentum."""
    if sectors:
        df = df[df.sector.isin(sectors)]
    rows = []
    for sector, g in df.groupby("sector", sort=False):
        g = g.sort_values("quarter")
        half = len(g) // 2
        prior, recent = g.iloc[:half], g.iloc[half:]
        first, last = g.iloc[0], g.iloc[-1]
        growth_recent = recent.revenue_growth_pct.mean()
        growth_prior = prior.revenue_growth_pct.mean()
        rows.append(
            {
                "sector": sector,
                "avg_growth_recent_pct": round(growth_recent, 2),
                "avg_growth_prior_pct": round(growth_prior, 2),
                "growth_change_pp": round(growth_recent - growth_prior, 2),
                "margin_latest_pct": round(last.operating_margin_pct, 2),
                "margin_change_pp": round(last.operating_margin_pct - first.operating_margin_pct, 2),
                "pe_latest": last.pe_ratio,
                "debt_to_equity": last.debt_to_equity,
                "total_return_pct": round((last.sector_index / 100 - 1) * 100, 2),  # index starts at 100
                "last4q_return_pct": round(recent.quarterly_return_pct.sum(), 2),
                "momentum": "Accelerating" if growth_recent > growth_prior + 0.5 else ("Decelerating" if growth_recent < growth_prior - 0.5 else "Stable"),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("avg_growth_recent_pct", ascending=False).reset_index(drop=True)
        out.insert(0, "growth_rank", range(1, len(out) + 1))
    return out


def comparison_table(trends: pd.DataFrame, sentiment: Optional[Dict[str, Dict]] = None) -> pd.DataFrame:
    """Compact side-by-side table for the brief, optionally joined with news sentiment."""
    if trends.empty:
        return trends
    t = trends[["sector", "avg_growth_recent_pct", "growth_change_pp", "margin_latest_pct", "pe_latest", "last4q_return_pct", "momentum"]].copy()
    t.columns = ["Sector", "Rev growth (last 4Q, %)", "Growth Δ (pp)", "Op margin (%)", "P/E", "Return last 4Q (%)", "Momentum"]
    if sentiment:
        t["News sentiment"] = t["Sector"].map(lambda s: sentiment.get(s, {}).get("label", "n/a"))
        t["Sentiment score"] = t["Sector"].map(lambda s: sentiment.get(s, {}).get("score", 0.0))
    return t


def to_markdown(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    if df.empty:
        return "_no data_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)
