"""Orchestration: Router → (simple Q&A | parallel research fan-out → Summary) → human approval → storage."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .agents import MarketResearchAgent, RAGQAAgent, RouterAgent, SummaryAgent, TrendAnalysisAgent
from .config import SECTORS, settings
from .memory import ConversationMemory
from .rag.store import VectorStore, build_index
from .storage import Storage


@dataclass
class ResearchRun:
    query: str
    sectors: List[str]
    research: Dict
    trend: Dict
    brief: str
    timings: Dict[str, float] = field(default_factory=dict)
    status: str = "pending_approval"  # pending_approval | approved | rejected
    revisions: int = 0
    saved_to: Optional[str] = None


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
        self.store.chunks, self.store.vectorizer, self.store.matrix = new.chunks, new.vectorizer, new.matrix
        return len(self.store)

    # ---- entry point ---------------------------------------------------------------
    def handle(self, query: str, memory: Optional[ConversationMemory] = None, force_route: Optional[str] = None) -> Dict:
        t0 = time.perf_counter()
        decision = self.router.route(query)
        if force_route:
            decision.route = force_route
        routed = time.perf_counter() - t0
        if decision.route == "simple_qa":
            out = self.qa.answer(query, memory, decision.sectors)
            return {"route": "simple_qa", "decision": decision, **out, "timings": {"router": routed}}
        run = self.research(query, decision.sectors)
        run.timings["router"] = routed
        return {"route": "research", "decision": decision, "run": run}

    # ---- parallel research workflow -------------------------------------------------
    def research(self, query: str, sectors: Optional[List[str]] = None) -> ResearchRun:
        sectors = sectors or list(SECTORS)
        timings: Dict[str, float] = {}

        def timed(name, fn):
            s = time.perf_counter()
            result = fn(query, sectors)
            timings[name] = round(time.perf_counter() - s, 2)
            return result

        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:  # fan-out
            f_research = pool.submit(timed, "market_research", self.market.run)
            f_trend = pool.submit(timed, "trend_analysis", self.trend.run)
            research, trend = f_research.result(), f_trend.result()  # fan-in
        timings["parallel_stage_wall"] = round(time.perf_counter() - start, 2)

        s = time.perf_counter()
        brief = self.summary.run(query, sectors, research, trend)["brief"]
        timings["summary"] = round(time.perf_counter() - s, 2)
        return ResearchRun(query, sectors, research, trend, brief, timings)

    # ---- human-in-the-loop ----------------------------------------------------------
    def approve(self, run: ResearchRun, edited_brief: Optional[str] = None) -> ResearchRun:
        if edited_brief is not None and edited_brief.strip():
            run.brief = edited_brief
        run.status = "approved"
        run.saved_to = self.storage.save_brief(run.brief, run.query)
        return run

    def reject(self, run: ResearchRun, feedback: str) -> ResearchRun:
        """Reject with feedback → Summary Agent regenerates (research is reused, not re-run)."""
        previous = run.brief
        run.brief = self.summary.run(run.query, run.sectors, run.research, run.trend,
                                     feedback=feedback, previous=previous)["brief"]
        run.revisions += 1
        run.status = "pending_approval"
        return run
