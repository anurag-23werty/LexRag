"""Deterministic generation metrics (no LLM)."""
from __future__ import annotations

import re

_MARKER = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_SENTENCE = re.compile(r"[^.;!?\n]+(?:[.;!?]+|\n|$)")


def refusal_metrics(answerable_pred: bool, gold_answerable: bool) -> dict[str, float]:
    """correct_decision: answered an answerable question, or refused an unanswerable one.
    false_refusal: refused although the corpus answers it. missed_refusal: answered an unanswerable one."""
    return {
        "correct_decision": float(answerable_pred == gold_answerable),
        "false_refusal": float(gold_answerable and not answerable_pred),
        "missed_refusal": float(not gold_answerable and answerable_pred),
    }


def citation_metrics(answer: dict, gold_refs: set[str]) -> dict[str, float]:
    """For answered, answerable items.
    cited_gold        any citation points at a gold provision
    citation_ref_precision  share of citations pointing at a gold provision (strict: a correct but non-gold
                      provision counts against it)
    citation_coverage share of answer sentences carrying a [n] marker
    grounded          system's own flag (≥1 verified citation, none dropped, no unsupported markers)
    """
    cits = answer.get("citations") or []
    refs = [c.get("ref") for c in cits]
    sentences = [s for s in _SENTENCE.findall(answer.get("answer", "")) if len(s.split()) >= 3]
    out = {
        "cited_gold": float(bool(gold_refs & set(refs))),
        "citation_coverage": (sum(bool(_MARKER.search(s)) for s in sentences) / len(sentences)) if sentences else 0.0,
        "grounded": float(bool(answer.get("grounded"))),
    }
    if refs:
        out["citation_ref_precision"] = sum(r in gold_refs for r in refs) / len(refs)
    return out
