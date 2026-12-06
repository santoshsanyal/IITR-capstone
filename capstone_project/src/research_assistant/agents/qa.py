"""Simple Q&A path: retrieval-augmented answer with short conversation memory."""
from __future__ import annotations

from typing import Dict, List, Optional

from ..config import settings
from ..llm import complete
from ..memory import ConversationMemory
from ..rag.store import VectorStore, format_context

SYSTEM = (
    "You are an investment research assistant. Answer ONLY from the numbered context excerpts. "
    "Cite sources inline like [1], [2]. If the context does not contain the answer, say so plainly. "
    "Keep answers under 150 words. The data is synthetic training data, not real market data."
)


class RAGQAAgent:
    name = "RAG Q&A"

    def __init__(self, store: VectorStore):
        self.store = store

    def answer(self, query: str, memory: Optional[ConversationMemory] = None,
               sectors: Optional[List[str]] = None) -> Dict:
        # Fold the last user turn into retrieval so follow-ups ("what about energy?") keep context.
        retrieval_q = query
        if memory and memory.last_user():
            retrieval_q = f"{memory.last_user()} {query}"
        hits = self.store.search(retrieval_q, k=settings.top_k, sectors=sectors or None)
        if not hits and sectors:
            hits = self.store.search(retrieval_q, k=settings.top_k)
        context = format_context(hits)
        prompt = f"Context:\n{context}\n\nQuestion: {query}"
        text = complete(SYSTEM, prompt, effort="low", history=memory.as_messages() if memory else None, where=self.name)
        if text is None:
            text = self._offline(query, hits)
        if memory:
            memory.add(query, text)
        return {"answer": text, "sources": hits}

    @staticmethod
    def _offline(query: str, hits: List[Dict]) -> str:
        if not hits:
            return "I could not find anything relevant in the indexed documents."
        lines = [f"Most relevant excerpts for: _{query}_ (offline mode — extractive answer)\n"]
        for i, h in enumerate(hits[:3], 1):
            snippet = h["text"][:350].rsplit(" ", 1)[0]
            lines.append(f"- [{i}] {snippet}… _(source: {h['source']})_")
        return "\n".join(lines)
