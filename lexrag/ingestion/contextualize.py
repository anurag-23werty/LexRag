"""Contextual retrieval (ARCHITECTURE.md §4.4): a short prefix situating each chunk in its act,
prepended before embedding and keyword indexing.

Modes
- none        no prefix
- structural  deterministic, free: "Bharatiya Nyaya Sanhita, 2023 › Chapter VI (Of Offences Affecting the
              Human Body) › Section 103 (Punishment for murder)."
- llm         an LLM writes 1–2 sentences from the chunk and its full provision (Anthropic-style
              contextual retrieval). Cached in Postgres, so each chunk is paid for once.
"""
from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import text

from lexrag.db.session import get_engine
from lexrag.ingestion.chunkers import Chunk, act_title
from lexrag.ingestion.structure import Provision
from lexrag.logger.custom_logger import GLOBAL_LOGGER as log

MODES = ("none", "structural", "llm")

LLM_PROMPT = """You are helping index Indian statutes for search.

<provision>
{provision}
</provision>

<chunk>
{chunk}
</chunk>

Write one or two sentences (max 60 words) that situate the chunk within the act: name the act, the \
Part/Chapter if known, the Article/Section, and what legal subject the chunk covers. Use plain words a \
student might search for. Reply with the sentences only."""


def structural_prefix(p: Provision) -> str:
    bits = [act_title(p.act).removeprefix("The ")]
    if p.part:
        bits.append(f"Part {p.part}" + (f" ({p.part_title})" if p.part_title else ""))
    if p.chapter:
        bits.append(f"Chapter {p.chapter}" + (f" ({p.chapter_title})" if p.chapter_title else ""))
    bits.append(p.label + (f" ({p.title})" if p.title and p.kind not in ("preamble", "schedule") else ""))
    return " › ".join(bits) + "."


def _cache_key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def _cache_get(keys: list[str]) -> dict[str, str]:
    if not keys:
        return {}
    with get_engine().connect() as conn:
        rows = conn.execute(text("SELECT key, prefix FROM context_cache WHERE key = ANY(:k)"), {"k": keys})
        return dict(rows.all())


def _cache_put(items: dict[str, str]) -> None:
    if not items:
        return
    with get_engine().begin() as conn:
        conn.execute(
            text("INSERT INTO context_cache (key, prefix) VALUES (:key, :prefix) ON CONFLICT (key) DO NOTHING"),
            [{"key": k, "prefix": v} for k, v in items.items()],
        )


def _llm_prefix(llm, provision: Provision, chunk: Chunk, retries: int = 4) -> str:
    prompt = LLM_PROMPT.format(provision=f"{provision.label}. {provision.title}\n{provision.text[:6000]}",
                               chunk=chunk.content)
    for attempt in range(retries):
        try:
            return llm.invoke(prompt).content.strip()
        except Exception as e:  # noqa: BLE001 — rate limits/transient errors from the provider
            wait = 2 ** attempt * 5
            log.warning("contextualize retry", attempt=attempt + 1, wait_s=wait, error=str(e)[:200])
            time.sleep(wait)
    raise RuntimeError(f"contextualize failed for {chunk.key}")


def contextualize(chunks: list[Chunk], provisions: dict[str, Provision], mode: str,
                  llm=None, model_name: str = "", workers: int = 4) -> None:
    """Set `chunk.context_prefix` in place."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "none":
        return
    if mode == "structural":
        for c in chunks:
            c.context_prefix = structural_prefix(provisions[c.refs[0]])
        return

    if llm is None:
        from lexrag.utils.model_loader import ModelLoader

        llm = ModelLoader().load_llm()
    keys = {c.key: _cache_key("llm", model_name, c.content, provisions[c.refs[0]].text) for c in chunks}
    cached = _cache_get(list(keys.values()))
    todo = [c for c in chunks if keys[c.key] not in cached]
    log.info("contextualize", mode=mode, total=len(chunks), cached=len(chunks) - len(todo))

    def work(c: Chunk) -> tuple[str, str]:
        return keys[c.key], _llm_prefix(llm, provisions[c.refs[0]], c)

    fresh: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (k, prefix) in enumerate(pool.map(work, todo), 1):
            fresh[k] = prefix
            if len(fresh) >= 50:
                _cache_put(fresh)
                cached.update(fresh)
                fresh = {}
                log.info("contextualize progress", done=i, todo=len(todo))
    _cache_put(fresh)
    cached.update(fresh)
    for c in chunks:
        c.context_prefix = cached[keys[c.key]]
