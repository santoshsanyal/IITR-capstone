"""Orchestration: Router → (simple Q&A | parallel research fan-out → Summary) → human approval → storage.

Execution pattern
-----------------
* Router decision (sequential)
* Market Research Agent ∥ Trend Analysis Agent  (parallel fan-out, ThreadPoolExecutor)
* fan-in → Summary Agent                         (sequential)
* human approval: approve / edit-and-approve / reject-with-feedback (→ Summary Agent again)

Failure handling: each parallel branch is isolated. If one branch raises, the run continues with a
degraded placeholder for that branch, the error is recorded in ``run.errors`` and shown to the reviewer.
If both branches fail the run raises ``ResearchFailed``.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import pandas as pd

from .agents import MarketResearchAgent, RAGQAAgent, RouterAgent, SummaryAgent, TrendAnalysisAgent
from .agents.router import _sectors_in
from .agents.summary import SummaryAgent as _Summary
from .config import SECTORS, settings
from .memory import ConversationMemory
from .rag.store import VectorStore, build_index
from .resilience import events, validate_feedback, validate_query, validate_sectors
from .storage import Storage
from .tools.kpi import to_markdown

log = logging.getLogger(__name__)


class ResearchFailed(RuntimeError):
    pass


@dataclass
class ResearchRun:
    query: str
    sectors: List[str]
    research: Dict
    trend: Dict
    brief: str
    timings: Dict[str, float] = field(default_factory=dict)
    status: str = "pending_approval"  # pending_approval | approved
    revisions: int = 0
    saved_to: Optional[str] = None
    errors: List[str] = field(default_factory=list)
    history: List[Dict[str, str]] = field(default_factory=list)  # audit trail of review actions


def _degraded_research(err: str) -> Dict:
    return {"agent": "Market Research Agent", "findings": f"_Market research unavailable: {err}_", "sources": []}


def _degraded_trend(err: str) -> Dict:
    empty = pd.DataFrame()
    return {"agent": "Trend Analysis Agent", "narrative": f"_Trend analysis unavailable: {err}_", "trends": empty,
            "sentiment": {}, "comparison": empty, "tool_calls": [], "tool_mode": "failed", "tool_output": err}


class ResearchAssistant:
    def __init__(self, store: Optional[VectorStore] = None, storage: Optional[Storage] = None):
        self.store = store or self._load_store()
        self.storage = storage or Storage()
        self.router = RouterAgent()
        self.qa = RAGQAAgent(self.store)
        self.market = MarketResearchAgent(self.store)
        self.trend = TrendAnalysisAgent(self.store)
        self.summary = SummaryAgent()

    @staticmethod
    def _load_store() -> VectorStore:
        vs = VectorStore.load(settings.index_dir)
        if len(vs) == 0 and settings.raw_dir.exists():
            vs = build_index(settings.raw_dir, settings.index_dir)
        return vs

    def reindex(self) -> int:
        new = build_index(settings.raw_dir, settings.index_dir)
        self.store.__dict__.update(new.__dict__)  # agents keep their reference to the same store
        return len(self.store)

    # ---- entry point ---------------------------------------------------------------
    def handle(self, query: str, memory: Optional[ConversationMemory] = None,
               force_route: Optional[str] = None) -> Dict:
        query = validate_query(query)  # raises ValidationError with a user-facing message
        events.drain()
        t0 = time.perf_counter()
        decision = self.router.route(query)
        if force_route:
            decision.route = force_route
        if not decision.sectors and memory and memory.last_user():
            # Context carry-over: "what about its margins?" keeps the sectors of the previous question.
            decision.sectors = _sectors_in(memory.last_user())
            if decision.sectors:
                decision.reason += f" · sectors carried over from conversation: {', '.join(decision.sectors)}"
        routed = round(time.perf_counter() - t0, 2)
        if decision.route == "simple_qa":
            out = self.qa.answer(query, memory, decision.sectors)
            return {"route": "simple_qa", "decision": decision, **out, "timings": {"router": routed},
                    "errors": events.drain()}
        run = self.research(query, decision.sectors, _validated=True)
        run.timings["router"] = routed
        if memory:
            memory.add(query, f"[Research brief drafted for {', '.join(run.sectors)} — pending human approval]")
        return {"route": "research", "decision": decision, "run": run}

    # ---- parallel research workflow -------------------------------------------------
    def research(self, query: str, sectors: Optional[List[str]] = None, _validated: bool = False) -> ResearchRun:
        if not _validated:
            query = validate_query(query)
        sectors = validate_sectors(sectors) or list(SECTORS)
        if len(self.store) == 0:
            raise ResearchFailed("No documents are indexed. Generate or upload data first.")
        timings: Dict[str, float] = {}
        errors: List[str] = []

        def branch(name: str, fn: Callable, degraded: Callable[[str], Dict]) -> Dict:
            s = time.perf_counter()
            try:
                return fn(query, sectors)
            except Exception as e:  # isolate the failure to this branch
                log.exception("%s failed", name)
                errors.append(f"{name} failed: {e.__class__.__name__}: {e}")
                return degraded(str(e))
            finally:
                timings[name] = round(time.perf_counter() - s, 2)

        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:  # fan-out
            f_r = pool.submit(branch, "market_research", self.market.run, _degraded_research)
            f_t = pool.submit(branch, "trend_analysis", self.trend.run, _degraded_trend)
            research, trend = f_r.result(), f_t.result()  # fan-in
        timings["parallel_stage_wall"] = round(time.perf_counter() - start, 2)
        if len(errors) == 2:
            raise ResearchFailed("Both research branches failed: " + "; ".join(errors))

        s = time.perf_counter()
        brief = self._summarise(query, sectors, research, trend, errors)
        timings["summary"] = round(time.perf_counter() - s, 2)
        errors += events.drain()
        return ResearchRun(query, sectors, research, trend, brief, timings, errors=errors)

    def _summarise(self, query, sectors, research, trend, errors, feedback=None, previous=None) -> str:
        try:
            return self.summary.run(query, sectors, research, trend, feedback=feedback, previous=previous)["brief"]
        except Exception as e:  # last resort: deterministic summary so the reviewer still gets a draft
            log.exception("Summary Agent failed")
            errors.append(f"summary failed: {e.__class__.__name__}: {e} — used template summary")
            table_md = to_markdown(trend["comparison"])
            sources = sorted({h["source"] for h in research.get("sources", [])})
            body = _Summary._offline(research, trend, table_md, sources, feedback)
            return _Summary._wrap(query, sectors, body)

    # ---- human-in-the-loop ----------------------------------------------------------
    def approve(self, run: ResearchRun, edited_brief: Optional[str] = None, reviewer: str = "analyst") -> ResearchRun:
        action = "approved"
        if edited_brief is not None and edited_brief.strip() and edited_brief != run.brief:
            run.brief, action = edited_brief, "edited and approved"
        run.status = "approved"
        run.saved_to = self.storage.save_brief(run.brief, run.query)
        run.history.append({"action": action, "by": reviewer, "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        run.errors += events.drain()
        return run

    def reject(self, run: ResearchRun, feedback: str, reviewer: str = "analyst") -> ResearchRun:
        """Reject with feedback → Summary Agent regenerates (research is reused, not re-run)."""
        feedback = validate_feedback(feedback)
        run.history.append({"action": "rejected", "by": reviewer, "feedback": feedback,
                            "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        run.brief = self._summarise(run.query, run.sectors, run.research, run.trend, run.errors,
                                    feedback=feedback, previous=run.brief)
        run.revisions += 1
        run.status = "pending_approval"
        run.errors += events.drain()
        return run
