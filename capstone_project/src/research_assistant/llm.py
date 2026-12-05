"""Thin wrapper around the Anthropic SDK with an offline fallback.

Every agent calls :func:`complete`. In ``offline`` mode (or ``auto`` mode with no
credentials) it returns ``None`` and the agent falls back to deterministic,
template-based output, so the whole project runs and is testable without an API key.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from .config import settings

log = logging.getLogger(__name__)

_client = None
_disabled_reason: Optional[str] = None


def _has_credentials() -> bool:
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
        return True
    # `ant auth login` stores a profile here; the SDK picks it up automatically.
    return (Path.home() / ".config" / "anthropic").exists()


def llm_enabled() -> bool:
    if _disabled_reason:
        return False
    if settings.llm_mode == "offline":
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

        _client = anthropic.Anthropic()
    return _client


def _text_of(response) -> str:
    return "".join(b.text for b in response.content if getattr(b, "type", "") == "text").strip()


def complete(
    system: str,
    user: str,
    *,
    effort: str = "medium",
    max_tokens: int = 16000,
    history: Optional[list] = None,
) -> Optional[str]:
    """Return Claude's text answer, or ``None`` when running offline / on failure in auto mode."""
    global _disabled_reason
    if not llm_enabled():
        return None

    import anthropic

    messages = list(history or []) + [{"role": "user", "content": user}]
    kwargs = dict(
        model=settings.model,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        output_config={"effort": effort},
    )
    client = _get_client()
    try:
        try:
            # Server-side refusal fallback: if the primary model declines, the API
            # re-runs the request on a fallback model inside the same call.
            response = client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        except TypeError:
            # Older SDK without the typed parameter: send the same fields as extra body.
            response = client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"],
                extra_body={"fallbacks": "default", "output_config": kwargs.pop("output_config")},
                **kwargs,
            )
    except anthropic.AuthenticationError as e:
        if settings.llm_mode == "auto":
            _disabled_reason = "authentication failed, switched to offline"
            log.warning("Claude authentication failed; switching to offline mode: %s", e)
            return None
        raise
    except anthropic.APIConnectionError as e:
        if settings.llm_mode == "auto":
            log.warning("Claude unreachable, using offline output for this call: %s", e)
            return None
        raise

    if response.stop_reason == "refusal":
        log.warning("Claude declined the request: %s", getattr(response, "stop_details", None))
        return None
    if response.stop_reason == "max_tokens":
        log.warning("Response hit max_tokens and may be truncated")
    return _text_of(response)
