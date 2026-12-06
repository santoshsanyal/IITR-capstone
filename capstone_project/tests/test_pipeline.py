"""End-to-end and unit tests. They run offline: no API key or AWS account needed.

Claude tool use is tested with a fake API client; FAISS embeddings are tested when the model is available.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ["LLM_MODE"] = "offline"
os.environ["S3_BUCKET"] = ""
os.environ.setdefault("EMBEDDING_BACKEND", "tfidf")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_assistant import config, llm  # noqa: E402
from research_assistant.resilience import (ValidationError, events, retry, validate_feedback,  # noqa: E402
                                           validate_query, validate_sectors, validate_upload)


@pytest.fixture(scope="session")
def assistant(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ra")
    config.settings.data_dir = tmp / "data"
    config.settings.output_dir = tmp / "outputs"
    config.settings.llm_mode = "offline"
    config.settings.s3_bucket = ""
    config.settings.embedding_backend = os.environ["EMBEDDING_BACKEND"]
    from research_assistant.data_gen.synthetic import generate_all
    from research_assistant.workflow import ResearchAssistant

    out = generate_all(config.settings.raw_dir, seed=7, n_news=20)
    assert len(out["reports"]) == 5 and len(out["news"]) == 20
    return ResearchAssistant()


# --------------------------------------------------------------------------- data + RAG
def test_index_built(assistant):
    assert len(assistant.store) > 0
    assert any(s.endswith("_market_report_fy2026.pdf") for s in assistant.store.sources())


def test_retrieval_filters_sector(assistant):
    hits = assistant.store.search("risks outlook", k=5, sectors=["Energy"])
    assert hits and all(h["sector"] == "Energy" for h in hits)


def test_faiss_embedding_backend(assistant):
    pytest.importorskip("faiss")
    pytest.importorskip("fastembed")
    from research_assistant.rag.store import VectorStore, load_chunks

    try:
        vs = VectorStore(backend="faiss")
        vs.add(load_chunks(sorted(config.settings.raw_dir.rglob("*_market_report_fy2026.pdf"))))
    except Exception as e:  # model download blocked in this environment
        pytest.skip(f"embedding model unavailable: {e}")
    hits = vs.search("energy commodity price volatility risk", k=3)
    assert hits and hits[0]["sector"] == "Energy"
    assert vs.backend_label.startswith("FAISS")


def test_corrupt_pdf_is_skipped(tmp_path):
    from research_assistant.rag.store import load_chunks

    bad = tmp_path / "broken_report.pdf"
    bad.write_bytes(b"%PDF-1.4 not really a pdf")
    events.drain()
    assert load_chunks([bad]) == []
    assert any("broken_report.pdf" in e for e in events.drain())


# --------------------------------------------------------------------------- agents + workflow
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
    follow = assistant.handle("And what does it say about margins?", mem)
    assert follow["route"] == "simple_qa"
    assert follow["decision"].sectors == ["Healthcare"]  # carried over from the previous turn
    assert len(mem.turns) == 2 and len(mem.as_messages()) == 4


def test_parallel_research_approve_reject(assistant):
    run = assistant.research("Compare Technology and Consumer", ["Technology", "Consumer"])
    for section in ("## Trend Summary", "## Investment Insights", "## Comparative Analysis", "## Key Risks"):
        assert section in run.brief
    assert {"market_research", "trend_analysis", "parallel_stage_wall", "summary"} <= set(run.timings)
    assert set(run.trend["comparison"]["Sector"]) == {"Technology", "Consumer"}
    assert run.trend["tool_calls"] and run.trend["tool_mode"] == "offline-fixed-order"
    assert run.errors == []

    run = assistant.reject(run, "Add more detail on valuation")
    assert run.revisions == 1 and run.status == "pending_approval"
    with pytest.raises(ValidationError):
        assistant.reject(run, " ")

    run = assistant.approve(run, edited_brief=run.brief + "\nReviewed by analyst.")
    assert run.status == "approved"
    assert [h["action"] for h in run.history] == ["rejected", "edited and approved"]
    saved = Path(run.saved_to)
    assert saved.exists() and "Reviewed by analyst." in saved.read_text()


def test_one_failed_branch_degrades_not_crashes(assistant, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("simulated outage")

    monkeypatch.setattr(assistant.market, "run", boom)
    run = assistant.research("Compare Energy and Financials", ["Energy", "Financials"])
    assert any("market_research failed" in e for e in run.errors)
    assert "## Trend Summary" in run.brief  # trend branch still produced the brief


def test_both_branches_failed_raises(assistant, monkeypatch):
    from research_assistant.workflow import ResearchFailed

    def boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(assistant.market, "run", boom)
    monkeypatch.setattr(assistant.trend, "run", boom)
    with pytest.raises(ResearchFailed):
        assistant.research("Compare Energy and Financials", ["Energy"])


# --------------------------------------------------------------------------- validation + retries
def test_input_validation():
    assert validate_query("  What is the outlook?  ") == "What is the outlook?"
    for bad in (None, "", "hi", "x" * 5000):
        with pytest.raises(ValidationError):
            validate_query(bad)
    with pytest.raises(ValidationError):
        validate_sectors(["Crypto"])
    assert validate_sectors(["Energy", "Energy"]) == ["Energy"]
    with pytest.raises(ValidationError):
        validate_upload("malware.exe", b"MZ...")
    with pytest.raises(ValidationError):
        validate_upload("fake.pdf", b"hello")
    validate_upload("ok.pdf", b"%PDF-1.7 ...")
    with pytest.raises(ValidationError):
        validate_feedback("")


def test_retry_backoff():
    calls = {"n": 0}

    @retry(attempts=3, base_delay=0.01)
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("transient")
        return "ok"

    assert flaky() == "ok" and calls["n"] == 3

    @retry(attempts=2, base_delay=0.01)
    def always_fails():
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        always_fails()


# --------------------------------------------------------------------------- Claude tool use (fake client)
def _msg(stop, *blocks):
    return SimpleNamespace(stop_reason=stop, content=list(blocks))


def test_trend_agent_tool_use_loop(assistant, monkeypatch):
    """Claude asks for two tools, gets the results in one message, then writes the narrative."""
    responses = [
        _msg("tool_use",
             SimpleNamespace(type="tool_use", id="t1", name="get_sector_trends", input={"sectors": ["Technology"]}),
             SimpleNamespace(type="tool_use", id="t2", name="get_news_sentiment", input={"sector": "Technology"})),
        _msg("end_turn", SimpleNamespace(type="text", text="Technology growth is accelerating.")),
    ]
    sent = []

    def fake_create(**kwargs):
        sent.append(kwargs)
        return responses.pop(0)

    monkeypatch.setattr(llm, "llm_enabled", lambda: True)
    monkeypatch.setattr(llm, "_create", fake_create)
    out = assistant.trend.run("Technology outlook", ["Technology"])

    assert out["tool_mode"] == "claude-tool-use"
    assert out["narrative"] == "Technology growth is accelerating."
    assert [c["name"] for c in out["tool_calls"]] == ["get_sector_trends", "get_news_sentiment"]
    assert "Technology" in out["tool_calls"][0]["output"]
    second = sent[1]["messages"][-1]["content"]  # both results returned in ONE user message
    assert [r["tool_use_id"] for r in second] == ["t1", "t2"]
    assert all(t.get("strict") for t in sent[0]["tools"])


def test_api_failure_falls_back_offline(assistant, monkeypatch):
    import anthropic
    import httpx

    def failing_create(**kwargs):
        req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        raise anthropic.InternalServerError("overloaded", response=httpx.Response(529, request=req), body=None)

    monkeypatch.setattr(llm, "llm_enabled", lambda: True)
    monkeypatch.setattr(llm, "_create", failing_create)
    monkeypatch.setattr(config.settings, "llm_mode", "auto")
    events.drain()
    run = assistant.research("Compare Technology and Energy", ["Technology", "Energy"])
    assert "## Trend Summary" in run.brief
    assert any("used offline output" in e for e in run.errors)
