"""Synthetic data generators: sector KPI table, market-report PDFs and financial-news PDFs.

All companies and figures are fictional. Output is reproducible for a given seed.
"""
from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib import colors

from ..config import SECTORS

COMPANIES: Dict[str, List[str]] = {
    "Technology": ["Nimbus Cloudworks", "Quantix Semiconductors", "Helio Software"],
    "Healthcare": ["Verdant Biologics", "CareLink Health", "Orion Diagnostics"],
    "Energy": ["SolaraGrid Power", "Northwind Petroleum", "Ampere Storage"],
    "Financials": ["Keystone Bancorp", "Atlas Payments", "Harbor Insurance"],
    "Consumer": ["Maple & Co Retail", "UrbanBite Foods", "Lumen Apparel"],
}

# Per-sector "personality": base growth, trend per quarter, base margin, volatility
PROFILE = {
    "Technology": (9.0, 0.6, 24.0, 2.0),
    "Healthcare": (6.0, 0.2, 18.0, 1.5),
    "Energy": (4.0, -0.5, 14.0, 3.0),
    "Financials": (5.0, 0.1, 30.0, 1.2),
    "Consumer": (3.5, -0.2, 9.0, 1.8),
}

QUARTERS = ["2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]

POS_TEMPLATES = [
    "{co} beats expectations as {sector_l} demand accelerates",
    "{co} raises full-year guidance on strong order backlog",
    "Analysts upgrade {co} after record quarterly revenue",
    "{co} expands margins with cost discipline and pricing power",
    "{co} wins major contract, shares rally",
]
NEG_TEMPLATES = [
    "{co} misses estimates amid weak {sector_l} demand",
    "{co} cuts guidance as input costs surge",
    "Regulators open probe into {co}; shares slump",
    "{co} warns of margin pressure and slowing growth",
    "Downgrade hits {co} on rising debt and falling orders",
]
NEU_TEMPLATES = [
    "{co} reports results in line with consensus",
    "{co} names new chief financial officer",
    "{co} holds annual investor day, reiterates outlook",
]
POS_BODY = (
    "{co} reported quarterly revenue growth of {g:.1f}%, ahead of analyst expectations. "
    "Management cited robust demand, improving pricing and strong execution. Operating margin "
    "expanded to {m:.1f}%, and the company raised its outlook for the coming year. Investors "
    "welcomed the upbeat guidance and the stock gained in heavy trading. Several analysts upgraded "
    "the shares, pointing to resilient growth and a healthy balance sheet."
)
NEG_BODY = (
    "{co} reported quarterly revenue growth of only {g:.1f}%, below expectations. Management "
    "pointed to weak demand, rising costs and supply disruption. Operating margin declined to "
    "{m:.1f}%, and the company lowered its guidance. Shares fell sharply as investors worried about "
    "slowing growth, margin pressure and elevated risk. One analyst downgraded the stock, citing "
    "uncertainty and a cautious outlook."
)
NEU_BODY = (
    "{co} reported revenue growth of {g:.1f}% with an operating margin of {m:.1f}%, broadly in line "
    "with consensus. Management reiterated its existing outlook and said it continues to monitor "
    "market conditions. The stock was little changed."
)


def generate_kpis(seed: int = 42) -> pd.DataFrame:
    """Quarterly KPI table per sector: revenue growth, margin, P/E, debt/equity, index return."""
    rng = np.random.default_rng(seed)
    rows = []
    for sector in SECTORS:
        g0, trend, m0, vol = PROFILE[sector]
        idx = 100.0
        for i, q in enumerate(QUARTERS):
            growth = g0 + trend * i + rng.normal(0, vol)
            margin = m0 + trend * 0.4 * i + rng.normal(0, vol / 2)
            ret = growth * 0.8 + rng.normal(0, vol * 1.5)
            idx *= 1 + ret / 100
            rows.append(
                {
                    "sector": sector,
                    "quarter": q,
                    "revenue_growth_pct": round(growth, 2),
                    "operating_margin_pct": round(margin, 2),
                    "pe_ratio": round(max(6.0, 14 + g0 + rng.normal(0, 2)), 1),
                    "debt_to_equity": round(max(0.1, 0.6 + (0.4 if sector in ("Energy", "Financials") else 0) + rng.normal(0, 0.1)), 2),
                    "sector_index": round(idx, 1),
                    "quarterly_return_pct": round(ret, 2),
                }
            )
    return pd.DataFrame(rows)


def _pdf(path: Path, title: str, blocks: List) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, title=title)
    doc.build(blocks)


def write_market_reports(kpis: pd.DataFrame, out_dir: Path, seed: int = 42) -> List[Path]:
    """One multi-section synthetic market report PDF per sector."""
    rnd = random.Random(seed)
    styles = getSampleStyleSheet()
    paths = []
    for sector in SECTORS:
        df = kpis[kpis.sector == sector].reset_index(drop=True)
        first, last = df.iloc[0], df.iloc[-1]
        recent, prior = df.tail(4), df.head(4)
        g_recent, g_prior = recent.revenue_growth_pct.mean(), prior.revenue_growth_pct.mean()
        diff = g_recent - g_prior
        direction = "accelerated" if diff > 0.5 else ("decelerated" if diff < -0.5 else "was broadly stable")
        stance = "Overweight" if g_recent > 6 and last.operating_margin_pct > 15 else ("Underweight" if g_recent < 4 else "Neutral")
        cos = COMPANIES[sector]
        leader = rnd.choice(cos)
        laggard = rnd.choice([c for c in cos if c != leader])
        perf = (last.sector_index / 100 - 1) * 100

        story = [
            Paragraph(f"{sector} Sector Market Report — FY2026 Review", styles["Title"]),
            Paragraph("Synthetic research report for training purposes. All companies and figures are fictional.", styles["Italic"]),
            Spacer(1, 12),
            Paragraph("Executive Summary", styles["Heading2"]),
            Paragraph(
                f"The {sector} sector delivered average revenue growth of {g_recent:.1f}% over the last four quarters, "
                f"compared with {g_prior:.1f}% in the prior four quarters, meaning growth {direction}. Operating margin moved "
                f"from {first.operating_margin_pct:.1f}% in {first.quarter} to {last.operating_margin_pct:.1f}% in {last.quarter}. "
                f"The sector index returned {perf:.1f}% over the two-year period. Our stance on the sector is {stance}.",
                styles["BodyText"],
            ),
            Paragraph("Key Drivers", styles["Heading2"]),
            Paragraph(
                f"Demand trends, pricing power and cost control are the main drivers in {sector}. {leader} is the sector "
                f"leader on execution, while {laggard} continues to lag peers on margins. Valuation stands at a P/E of "
                f"{last.pe_ratio:.1f}x and leverage at a debt-to-equity ratio of {last.debt_to_equity:.2f}.",
                styles["BodyText"],
            ),
            Paragraph("Risks", styles["Heading2"]),
            Paragraph(
                {
                    "Technology": "Semiconductor supply constraints, regulatory scrutiny of AI and cloud pricing competition.",
                    "Healthcare": "Drug-pricing reform, clinical-trial failures and reimbursement changes.",
                    "Energy": "Commodity price volatility, transition policy uncertainty and capital intensity.",
                    "Financials": "Credit losses, interest-rate shifts and tighter capital requirements.",
                    "Consumer": "Weak discretionary spending, wage inflation and inventory overhang.",
                }[sector],
                styles["BodyText"],
            ),
            Paragraph("Quarterly KPIs", styles["Heading2"]),
        ]
        table_data = [["Quarter", "Rev growth %", "Op margin %", "P/E", "D/E", "Return %"]] + [
            [r.quarter, f"{r.revenue_growth_pct:.1f}", f"{r.operating_margin_pct:.1f}", f"{r.pe_ratio:.1f}", f"{r.debt_to_equity:.2f}", f"{r.quarterly_return_pct:.1f}"]
            for r in df.itertuples()
        ]
        t = Table(table_data)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey), ("GRID", (0, 0), (-1, -1), 0.25, colors.grey)]))
        story += [t, Spacer(1, 12), Paragraph("Outlook", styles["Heading2"]), Paragraph(
            f"We expect {sector} growth to {'remain above' if g_recent > 5 else 'stay below'} the market average in 2027. "
            f"Investors should watch {leader} and {laggard} as bellwethers.", styles["BodyText"])]
        p = out_dir / f"{sector.lower()}_market_report_fy2026.pdf"
        _pdf(p, f"{sector} Market Report", story)
        paths.append(p)
    return paths


def write_news_pdfs(kpis: pd.DataFrame, out_dir: Path, n: int = 40, seed: int = 42) -> List[Path]:
    """Short dated financial-news articles, tone biased by each sector's recent KPI trend."""
    rnd = random.Random(seed)
    styles = getSampleStyleSheet()
    start = date(2026, 1, 5)
    paths = []
    for i in range(n):
        sector = SECTORS[i % len(SECTORS)]
        co = rnd.choice(COMPANIES[sector])
        recent = kpis[kpis.sector == sector].tail(4)
        base_g = float(recent.revenue_growth_pct.mean())
        base_m = float(recent.operating_margin_pct.mean())
        p_pos = min(0.85, max(0.15, 0.5 + (base_g - 5) / 12))
        r = rnd.random()
        # Tone drives the numbers in the article so text and figures stay consistent.
        if r < p_pos * 0.85:
            tone, head, body, shift = "positive", rnd.choice(POS_TEMPLATES), POS_BODY, rnd.uniform(0.5, 3)
        elif r < 0.85:
            tone, head, body, shift = "negative", rnd.choice(NEG_TEMPLATES), NEG_BODY, -rnd.uniform(0.5, 3)
        else:
            tone, head, body, shift = "neutral", rnd.choice(NEU_TEMPLATES), NEU_BODY, rnd.uniform(-0.5, 0.5)
        g, m = base_g + shift, base_m + shift / 2
        d = start + timedelta(days=i * 8 + rnd.randint(0, 5))
        headline = head.format(co=co, sector_l=sector.lower())
        story = [
            Paragraph("Synthetic Market Wire — fictional news for training", styles["Italic"]),
            Paragraph(headline, styles["Heading1"]),
            Paragraph(f"Date: {d.isoformat()} | Sector: {sector} | Company: {co}", styles["BodyText"]),
            Spacer(1, 8),
            Paragraph(body.format(co=co, g=g, m=m), styles["BodyText"]),
        ]
        p = out_dir / f"news_{d.isoformat()}_{sector.lower()}_{i:03d}.pdf"
        _pdf(p, headline, story)
        paths.append(p)
    return paths


def generate_all(raw_dir: Path, seed: int = 42, n_news: int = 40) -> Dict[str, object]:
    kpis = generate_kpis(seed)
    # Replace earlier generated PDFs (uploads in raw/uploads are left alone) so stale files are not indexed.
    for sub, pattern in (("reports", "*_market_report_fy2026.pdf"), ("news", "news_*.pdf")):
        for old in (raw_dir / sub).glob(pattern):
            old.unlink()
    kpi_path = raw_dir / "kpis" / "sector_kpis.csv"
    kpi_path.parent.mkdir(parents=True, exist_ok=True)
    kpis.to_csv(kpi_path, index=False)
    reports = write_market_reports(kpis, raw_dir / "reports", seed)
    news = write_news_pdfs(kpis, raw_dir / "news", n_news, seed)
    return {"kpis": kpi_path, "reports": reports, "news": news}
