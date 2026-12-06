"""Error handling helpers: retry with exponential back-off, input validation and a per-run event log."""
from __future__ import annotations

import functools
import logging
import random
import re
import threading
import time
from typing import Callable, List, Optional, Sequence, Tuple, Type, TypeVar

from .config import SECTORS, settings

log = logging.getLogger(__name__)
T = TypeVar("T")


class ValidationError(ValueError):
    """Raised for bad user input; the message is safe to show in the UI."""


# --------------------------------------------------------------------------- retries
def retry(
    attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    exceptions: Tuple[Type[BaseException], ...] = (Exception,),
    on_retry: Optional[Callable[[int, BaseException], None]] = None,
):
    """Retry a function with exponential back-off and jitter.

    Used for S3 and embedding-model calls. Claude API calls use the SDK's own retry logic
    (``max_retries``), which already backs off on 429 / 5xx / connection errors.
    """

    def deco(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs) -> T:
            for attempt in range(1, attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as e:  # noqa: PERF203
                    if attempt == attempts:
                        raise
                    delay = min(max_delay, base_delay * 2 ** (attempt - 1)) * (0.5 + random.random() / 2)
                    log.warning("%s failed (attempt %d/%d): %s; retrying in %.1fs", fn.__name__, attempt, attempts, e, delay)
                    if on_retry:
                        on_retry(attempt, e)
                    time.sleep(delay)
            raise RuntimeError("unreachable")

        return wrapper

    return deco


# --------------------------------------------------------------------------- events
class EventLog:
    """Thread-safe list of warnings raised during a run (shown in the UI and the brief metadata)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: List[str] = []

    def add(self, message: str) -> None:
        log.warning(message)
        with self._lock:
            self._events.append(message)

    def drain(self) -> List[str]:
        with self._lock:
            out, self._events = self._events, []
        return out


events = EventLog()


# --------------------------------------------------------------------------- validation
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def validate_query(query: Optional[str]) -> str:
    if query is None:
        raise ValidationError("Please enter a question.")
    q = _CONTROL.sub("", str(query)).strip()
    if len(q) < 3:
        raise ValidationError("The question is too short. Please ask a full question.")
    if len(q) > settings.max_query_chars:
        raise ValidationError(f"The question is too long ({len(q)} characters; limit {settings.max_query_chars}).")
    return q


def validate_sectors(sectors: Optional[Sequence[str]]) -> List[str]:
    if not sectors:
        return []
    unknown = [s for s in sectors if s not in SECTORS]
    if unknown:
        raise ValidationError(f"Unknown sector(s): {', '.join(unknown)}. Choose from {', '.join(SECTORS)}.")
    return list(dict.fromkeys(sectors))


ALLOWED_UPLOADS = {".pdf", ".txt", ".md"}


def validate_upload(filename: str, data: bytes) -> None:
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    if ext not in ALLOWED_UPLOADS:
        raise ValidationError(f"{filename}: unsupported file type. Allowed: {', '.join(sorted(ALLOWED_UPLOADS))}.")
    if len(data) == 0:
        raise ValidationError(f"{filename}: file is empty.")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise ValidationError(f"{filename}: larger than {settings.max_upload_mb} MB.")
    if ext == ".pdf" and not data.startswith(b"%PDF"):
        raise ValidationError(f"{filename}: not a valid PDF file.")


def validate_feedback(feedback: Optional[str]) -> str:
    f = _CONTROL.sub("", feedback or "").strip()
    if len(f) < 3:
        raise ValidationError("Please describe what should change in the brief.")
    return f[:2000]
