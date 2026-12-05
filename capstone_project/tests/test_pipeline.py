"""Offline end-to-end tests: no API key or AWS account needed."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ["LLM_MODE"] = "offline"
os.environ["S3_BUCKET"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_assistant import config  # noqa: E402


@pytest.fixture(scope="session")
def assistant(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ra")
    config.settings.data_dir = tmp / "data"
    config.settings.output_dir = tmp / "outputs"
    config.settings.llm_mode = "offline"
    config.settings.s3_bucket = ""
    from research_assistant.data_gen.synthetic import generate_all
    from research_assistant.workflow import ResearchAssistant

    out = generate_all(config.settings.raw_dir, seed=7, n_news=20)
    assert len(out["reports"]) == 5 and len(out["news"]) == 20
    return ResearchAssistant()


def test_index_built(assistant):
    assert len(assistant.store) > 0
    assert any(s.endswith("_market_report_fy2026.pdf") for s in assistant.store.sources())


def test_retrieval_filters_sector(assistant):
    hits = assistant.store.search("risks outlook", k=5, sectors=["Energy"])
    assert hits and all(h["sector"] == "Energy" for h in hits)


def test_router(assistant):
    assert assistant.router.route("Compare Technology and Energy").route == "research"
    assert assistant.router.route("What is the P/E of Healthcare?").route == "simple_qa"


def test_kpi_and_sentiment_tools():
    from research_assistant.data_gen.synthetic import generate_kpis
    from research_assistant.tools import kpi, sentiment

    t = kpi.sector_trends(generate_kpis(1), ["Technology", "Consumer"])
    assert list(t.growth_rank) == [1, 2]
    assert sentiment.score_text("beats expectations, raises guidance, strong") > 0
    assert sentiment.score_text("misses estimates, cuts guidance, weak") < 0


def test_simple_qa_with_memory(assistant):
    from research_assistant.memory import ConversationMemory

    mem = ConversationMemory()
    out = assistant.handle("What risks does the Healthcare report mention?", mem)
    assert out["route"] == "simple_qa" and out["sources"]
    assert len(mem.turns) == 1


def test_parallel_research_approve_reject(assistant):
    run = assistant.research("Compare Technology and Consumer", ["Technology", "Consumer"])
    for section in ("## Trend Summary", "## Investment Insights", "## Comparative Analysis", "## Key Risks"):
        assert section in run.brief
    assert {"market_research", "trend_analysis", "parallel_stage_wall", "summary"} <= set(run.timings)
    assert set(run.trend["comparison"]["Sector"]) == {"Technology", "Consumer"}

    run = assistant.reject(run, "Add more detail on valuation")
    assert run.revisions == 1 and run.status == "pending_approval"

    run = assistant.approve(run, edited_brief=run.brief + "\nReviewed by analyst.")
    assert run.status == "approved"
    saved = Path(run.saved_to)
    assert saved.exists() and "Reviewed by analyst." in saved.read_text()
