"""Claude wrapper: plain completions and a tool-use loop, with retries and an offline fallback.

Error handling strategy
-----------------------
* Transient errors (429 rate limit, 5xx, timeouts, connection errors) are retried by the
  Anthropic SDK with exponential back-off (``max_retries`` = LLM_MAX_RETRIES, default 3).
* If a call still fails in ``auto`` mode, the agent falls back to its deterministic offline
  output for that call and the event is recorded (shown in the UI), so one bad call never
  crashes a research run. In ``claude`` mode the error is raised instead.
* Authentication failures switch the whole process to offline mode.
* ``refusal`` and ``max_tokens`` stop reasons are detected and handled.
* Requests opt into the API's server-side refusal fallback.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .config import settings
from .resilience import events

log = logging.getLogger(__name__)

_client = None
_disabled_reason: Optional[str] = None
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _has_credentials() -> bool:
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").exists()  # `ant auth login` profile


def llm_enabled() -> bool:
    if _disabled_reason or settings.llm_mode == "offline":
        return False
    if settings.llm_mode == "claude":
        return True
    return _has_credentials()


def mode_label() -> str:
    if llm_enabled():
        return f"Claude ({settings.model})"
    return "Offline (deterministic, no API calls)" + (f" — {_disabled_reason}" if _disabled_reason else "")


def _get_client():
    global _client
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic(max_retries=settings.llm_max_retries, timeout=settings.llm_timeout_s)
    return _client


def _text_of(response) -> str:
    return "".join(b.text for b in response.content if getattr(b, "type", "") == "text").strip()


def _create(**kwargs):
    return _get_client().beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)


def _call(where: str, **kwargs):
    """One API call with error classification. Returns the response, or None to signal 'use offline output'."""
    global _disabled_reason
    import anthropic

    try:
        response = _create(**kwargs)
    except anthropic.AuthenticationError as e:
        if settings.llm_mode == "auto":
            _disabled_reason = "authentication failed, switched to offline"
            events.add(f"{where}: Claude authentication failed — switched to offline mode ({e.__class__.__name__}).")
            return None
        raise
    except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError,
            anthropic.APITimeoutError, anthropic.APIStatusError) as e:
        # The SDK has already retried with back-off; degrade gracefully in auto mode.
        if settings.llm_mode == "auto":
            events.add(f"{where}: Claude call failed after {settings.llm_max_retries} retries "
                       f"({e.__class__.__name__}) — used offline output.")
            return None
        raise

    if response.stop_reason == "refusal":
        events.add(f"{where}: Claude declined the request — used offline output.")
        return None
    if response.stop_reason == "max_tokens":
        events.add(f"{where}: response hit the token limit and may be truncated.")
    return response


def complete(system: str, user: str, *, effort: str = "medium", max_tokens: int = 16000,
             history: Optional[list] = None, where: str = "LLM") -> Optional[str]:
    """Return Claude's text answer, or None when offline / when the call failed in auto mode."""
    if not llm_enabled():
        return None
    messages = list(history or []) + [{"role": "user", "content": user}]
    response = _call(where, model=settings.model, max_tokens=max_tokens, system=system,
                     messages=messages, output_config={"effort": effort})
    return _text_of(response) if response is not None else None


# --------------------------------------------------------------------------- tool use
@dataclass
class ToolRunResult:
    text: Optional[str]
    calls: List[Dict[str, Any]] = field(default_factory=list)  # {"name", "input", "output", "error"}


def run_tools(system: str, user: str, tools: List[Dict], execute: Callable[[str, Dict], str], *,
              effort: str = "medium", max_turns: int = 8, where: str = "Tool agent") -> Optional[ToolRunResult]:
    """Manual agentic loop: Claude decides which tools to call; we execute them and send results back.

    Returns None when offline or when the API failed in auto mode (caller uses its offline path).
    """
    if not llm_enabled():
        return None
    messages: List[Dict] = [{"role": "user", "content": user}]
    calls: List[Dict[str, Any]] = []
    nudged = False
    for _ in range(max_turns):
        response = _call(where, model=settings.model, max_tokens=16000, system=system, tools=tools,
                         messages=messages, output_config={"effort": effort})
        if response is None:
            return None
        if response.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": response.content})
            continue
        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if not tool_uses:
            if not calls and not nudged:
                # tool_choice "auto" does not guarantee a call: re-prompt once.
                nudged = True
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": "Use the tools to get the data before answering."})
                continue
            return ToolRunResult(_text_of(response), calls)
        messages.append({"role": "assistant", "content": response.content})
        results = []
        for tu in tool_uses:  # all results go back in ONE user message
            entry = {"name": tu.name, "input": tu.input, "output": "", "error": False}
            try:
                entry["output"] = execute(tu.name, tu.input)
            except Exception as e:  # tool errors go back to Claude, not up the stack
                entry.update(output=f"Error: {e}", error=True)
                events.add(f"{where}: tool {tu.name} failed: {e}")
            calls.append(entry)
            results.append({"type": "tool_result", "tool_use_id": tu.id, "content": entry["output"],
                            **({"is_error": True} if entry["error"] else {})})
        messages.append({"role": "user", "content": results})
    events.add(f"{where}: stopped after {max_turns} tool turns.")
    return ToolRunResult(None, calls)


def to_json(obj: Any) -> str:
    return json.dumps(obj, default=str, indent=1)
