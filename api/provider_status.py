"""Can the site answer questions right now? Known from the last answer, and from a key check at startup.

`/api/health` reports it. The response stays HTTP 200 even when answers fail: the acts can still be read, and Render
would restart a server or reject a deploy for a problem that only a new key can fix.
"""
from __future__ import annotations

from datetime import UTC, datetime

import httpx

from lexrag.logger.custom_logger import GLOBAL_LOGGER as log
from lexrag.query.llm_call import error_kind

KEY_CHECKS = {"groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1/models"),          # neither uses any quota
              "openrouter": ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/key")}
OWNER_FAULT = "Answers are unavailable because of a fault on this site. You can still read the acts."
MESSAGES = {
    "key": OWNER_FAULT,
    "credit": OWNER_FAULT,
    "busy": "The site has reached its limit for answers. Try again in a few minutes.",
    "down": "The service that writes the answers is not responding. Try again in a minute.",
    "error": "Something went wrong answering this question.",
}
_state: dict = {}


def reset() -> None:
    _state.clear()
    _state.update(answers="unknown", problem=None, checked_at=None)


reset()


def _set(answers: str, problem: str | None = None) -> None:
    _state.update(answers=answers, problem=problem, checked_at=datetime.now(UTC).isoformat(timespec="seconds"))


def current() -> dict:
    return dict(_state)


def search() -> str:
    """keyword-only: the embedding service refused the last request, so questions are matched by words, not meaning."""
    from lexrag.ingestion import embed

    return "unknown" if embed.last_problem is None else "keyword-only" if embed.last_problem else "ok"


def answered() -> None:
    _set("ok")


def failed(e: BaseException, **context) -> str:
    """Log the failure in plain words, remember it, and return what to tell the visitor."""
    kind = error_kind(e)
    _set("failing", kind)
    what = {"key": "model provider rejected the API key: replace it (GROQ_API_KEY or OPENROUTER_API_KEY)",
            "credit": "model provider account is out of credit",
            "busy": "model provider rate limit reached", "down": "model provider is not responding"}
    log.error(what.get(kind, "chat failed"), problem=kind, error=str(e)[:500], **context)
    return MESSAGES[kind]


def check_key() -> None:
    """At startup, so a bad key shows in the deploy's own log instead of waiting for a visitor to hit it."""
    from lexrag.utils.model_loader import ApiKeyManager

    try:
        keys = ApiKeyManager()
        name, url = KEY_CHECKS[keys.default_llm_provider()]
        r = httpx.get(url, headers={"Authorization": f"Bearer {keys.get(name)}"}, timeout=10)
    except Exception as e:  # noqa: BLE001 — the check must never stop the server
        # Only the error's type: some messages (httpx's illegal-header error) repeat the request headers, key included.
        log.warning("model provider key could not be checked", error=type(e).__name__)
        return
    if r.status_code in (401, 403):
        _set("failing", "key")
        log.error(f"model provider rejected the API key: replace {name}", status=r.status_code)
    elif r.is_success:
        log.info("model provider accepted the API key", key=name)
    else:
        log.warning("model provider key could not be checked", status=r.status_code)
