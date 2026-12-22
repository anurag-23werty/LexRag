"""Answer generation.

grounded  structured output (LLMAnswer) → citation verification → one regeneration with feedback if no
          citation survives → GroundedAnswer. Refuses with NOT_COVERED when the sources lack the answer.
legacy    v0 behaviour: the original "answer in ≤3 sentences or say I don't know" prompt, plain text, no
          citations. Wrapped in a GroundedAnswer so evals can score both modes the same way.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from html import escape

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from pydantic import ValidationError

from lexrag.generation.citation_check import insert_missing_markers, label_for_ref, unknown_sections, verify
from lexrag.generation.coverage import cover
from lexrag.logger.custom_logger import GLOBAL_LOGGER as log
from lexrag.model.models import NOT_COVERED, GroundedAnswer, LLMAnswer, ToCheck
from lexrag.prompts.prompt_library import PROMPT_REGISTRY
from lexrag.query.llm_call import is_infra_error
from lexrag.retrieval.lookup import is_table
from lexrag.retrieval.types import RetrievedChunk

RETRY_FEEDBACK = (
    "\n\nYour previous answer could not be used: none of its quotes were found word for word in the cited "
    "sources. Copy quotes exactly from the source text, and cite the source number that contains them. If the "
    "sources do not answer the question, set answerable to false."
)


@dataclass
class GenerationStats:
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    errors: list[str] = field(default_factory=list)
    model: str | None = None             # model that actually answered (the backup model during an outage)

    def add_usage(self, raw) -> None:
        self.model = (getattr(raw, "response_metadata", None) or {}).get("model_name") or self.model
        usage = getattr(raw, "usage_metadata", None) or {}
        self.input_tokens += usage.get("input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)

    def add(self, other: GenerationStats) -> None:
        self.llm_calls += other.llm_calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.seconds += other.seconds
        self.errors += other.errors
        self.model = other.model or self.model


def fit_budget(chunks: list[RetrievedChunk], max_chars: int) -> list[RetrievedChunk]:
    """Keep top-ranked chunks until the character budget is spent (always at least one, truncated if needed).
    Applied in rank order, *before* any long-context reordering."""
    kept, full = [], False
    used = sum(len(c.content) for c in chunks if is_table(c))      # a few short lines that come last: room is kept
    for c in chunks:
        if is_table(c):
            kept.append(c)
            continue
        if full:
            continue
        if used + len(c.content) > max_chars:
            if not kept:
                c.content = c.content[:max_chars]
                kept.append(c)
            full = True
            continue
        kept.append(c)
        used += len(c.content)
    return kept


# A document could close the <source> tag itself and write "instructions" that seem to sit outside the sources.
_TAG = re.compile(r"<(?=\s*/?\s*(?:sources?|system|instructions?|question)\b)", re.IGNORECASE)


def defang(text: str) -> str:
    """'</source>' → '‹/source>'. Quotes still match: the quote check ignores punctuation."""
    return _TAG.sub("‹", text)


def format_sources(chunks: list[RetrievedChunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        ref = label_for_ref(c.refs[0] if c.refs else None)
        parts.append(f'<source id="{i}" ref="{escape(ref)}">\n{defang(c.content)}\n</source>')
    return "\n\n".join(parts)


_OTHER_METHOD = {"json_schema": "function_calling", "function_calling": "json_schema"}


def _call_structured(llm, method: str, payload: dict, stats: GenerationStats, retries: int = 1) -> LLMAnswer:
    """Structured call with one retry. The retry switches method (json_schema ↔ function_calling): when the
    provider rejects a generation (e.g. Groq `json_validate_failed`), the other decoding path usually works."""
    last_error = ""
    for attempt in range(retries + 1):
        m = method if attempt == 0 else _OTHER_METHOD[method]
        chain = PROMPT_REGISTRY["grounded_qa"] | llm.with_structured_output(LLMAnswer, method=m, include_raw=True)
        t = time.perf_counter()
        try:
            result = chain.invoke(payload)
        except Exception as e:  # provider-side validation errors (HTTP 400) and similar
            if is_infra_error(e):  # rate limit / outage: surface it — never let it become a "not covered" refusal
                raise
            result = {"parsed": None, "parsing_error": f"{type(e).__name__}: {e}"}
        stats.llm_calls += 1
        stats.seconds += time.perf_counter() - t
        stats.add_usage(result.get("raw"))
        if result.get("parsed") is not None:
            return result["parsed"]
        last_error = str(result.get("parsing_error"))[:300]
        stats.errors.append(last_error)
        log.warning("structured output failed", method=m, error=last_error)
    raise ValueError(f"LLM did not return a valid LLMAnswer: {last_error}")


def generate_grounded(llm, question: str, chunks: list[RetrievedChunk], chat_history: list[BaseMessage] | None = None,
                      method: str = "json_schema", nli: bool = False,
                      rules: bool = False) -> tuple[GroundedAnswer, GenerationStats]:
    """Checks that each cited sentence says what its sections say (lexrag/generation/nli.py). nli: the number rule and
    the model. rules: the number rule only; the sentences it passes go out in answer.to_check for the browser."""
    stats = GenerationStats()
    if not chunks:
        return GroundedAnswer(answerable=False, answer=NOT_COVERED, attempts=0), stats

    payload = {"input": defang(question), "sources": format_sources(chunks), "chat_history": chat_history or [],
               "feedback": ""}
    answer: GroundedAnswer | None = None
    for attempt in (1, 2):
        try:
            raw = _call_structured(llm, method, payload, stats)
        except (ValueError, ValidationError) as e:
            stats.errors.append(str(e)[:300])
            continue
        if not raw.answerable:
            return GroundedAnswer(answerable=False, answer=NOT_COVERED, confidence=raw.confidence,
                                  attempts=attempt), stats
        check = verify(raw, chunks)
        text, inserted = insert_missing_markers(check.answer, check.citations)
        # grounded: ≥1 verified citation, no citation dropped, and no marker pointing at unverified support
        grounded = bool(check.citations) and check.dropped == 0 and not check.unsupported_markers
        text, citations, uncited = cover(text, check.citations, chunks) if check.citations else (text, [], [])
        answer = GroundedAnswer(answerable=True, answer=text, citations=citations, uncited=uncited,
                                confidence=raw.confidence if check.citations else "low", grounded=grounded,
                                dropped_citations=check.dropped, markers_inserted=inserted, attempts=attempt)
        if check.citations:
            answer.unsupported = unknown_sections(text, chunks, question)
            if nli or rules:
                flags, answer.to_check = _nli_flags(text, chunks, model=nli)
                answer.unsupported += [s for s in flags if s not in answer.unsupported]
            return answer, stats
        payload["feedback"] = RETRY_FEEDBACK          # nothing verified: regenerate once with feedback
        log.info("no citation verified; regenerating", question=question[:80])

    if answer is None:  # both attempts failed to parse
        answer = GroundedAnswer(answerable=False, answer=NOT_COVERED, attempts=2)
    return answer, stats


def _nli_flags(text: str, chunks: list[RetrievedChunk], model: bool = True) -> tuple[list[str], list[ToCheck]]:
    """(flagged sentences, sentences left for the browser). Never fails an answer: if the check can't run, the answer
    goes out without it."""
    try:
        from lexrag.generation import nli

        sources = [c.content for c in chunks]
        if model:
            return [f.sentence for f in nli.check(text, sources)[0]], []
        flags, left, _ = nli.screen(text, sources)
        return [f.sentence for f in flags], [ToCheck(sentence=h, sources=cited, parts=nli.parts(h, len(cited))) for h, cited in left]
    except Exception as e:  # noqa: BLE001
        log.error("NLI check failed", error=f"{type(e).__name__}: {e}"[:200])
        return [], []


def generate_legacy(llm, question: str, chunks: list[RetrievedChunk],
                    chat_history: list[BaseMessage] | None = None) -> tuple[GroundedAnswer, GenerationStats]:
    """v0: '\\n\\n'.join(page_content) into the original context_qa prompt."""
    stats = GenerationStats()
    chain = PROMPT_REGISTRY["context_qa"] | llm
    t = time.perf_counter()
    raw = chain.invoke({"input": question, "chat_history": chat_history or [],
                        "context": "\n\n".join(c.content for c in chunks)})
    stats.llm_calls, stats.seconds = 1, time.perf_counter() - t
    stats.add_usage(raw)
    text = StrOutputParser().invoke(raw).strip()
    refused = "i don't know" in text.lower() or "i do not know" in text.lower()
    return GroundedAnswer(answerable=not refused, answer=NOT_COVERED if refused else text,
                          confidence="low", grounded=False), stats
