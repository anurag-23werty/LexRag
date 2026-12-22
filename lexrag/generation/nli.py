"""Does each sentence say what the sections it cites say?

The quote check proves that a quote is real, not that the sentence around it reads the quote correctly: "may extend to
three years [1]" can sit next to a real quote about seven years. This runs a natural language inference (NLI) model on
every cited sentence, with the cited sections as the premise, and flags the sentences it doesn't find supported.

Two tests, either one flags a sentence:
1. Numbers and legal terms (bailable, cognizable) in the sentence must appear in a cited section. No model, so it is
   exact: changed numbers are the commonest dangerous mistake and NLI models are weak on them.
2. An NLI model must find the sentence entailed by some window of a cited section. It is DeBERTa-v3-xsmall trained on
   MNLI, FEVER, ANLI and LingNLI (MIT licence, 87 MB as int8 ONNX), chosen over a 3-class xsmall model, DeBERTa-v3-base
   and Vectara's HHEM-2.1 by testing all four on 129 labelled sentences from LexRAG's own answers (docs/FINDINGS.md).

On sentences it wasn't tuned on, both tests together caught 58% of wrong sentences and wrongly flagged 5% of right
ones (130 labelled sentences, evals/nli_check.py). Changed numbers are caught almost always; subtle legal misreadings ("a right to be present" becoming "must be
present") mostly are not. So a flag means "read the section", and no flag does not mean "verified".

It needs about 350 MB of memory and 80 ms per window on one CPU, about 1 s per answer. On a tenth of a CPU (Render's
free plan) that is about 40 s, so the live site runs the model only when LEXRAG_NLI=1. Otherwise it runs the number
rule (no model, about a millisecond) and sends the sentences left over to the reader's browser, which can run the same
pinned model with onnxruntime-web (web/lib/nli.worker.ts). The answer test always runs both.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from lexrag.generation.citation_check import SENTENCE, markers_in, quote_found
from lexrag.generation.coverage import _LIST_MARK, _NOT_A_CLAIM, _claims, _tokens

REPO = "MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary"
REVISION = "b80e2b3219194b8685948dedfb73d594ed088732"
ONNX = "onnx/model_quantized.onnx"
SHA256 = "7a2d2f5608a8ee0a8a098d6efe4f9f14a14e210c4994cf7ec45110b423287ef9"
ENTAILMENT = 0                 # id2label: 0 entailment, 1 not_entailment
THRESHOLD = 0.2                # below this, a sentence is flagged (picked with false alarms under 5%)
WINDOW, STRIDE = 180, 90       # words of a section per premise; sections are longer than the model was trained on
MIN_WORDS = 3


def live() -> bool:
    """Whether the live site checks answers (the answer test always does)."""
    return os.getenv("LEXRAG_NLI", "0") == "1"


def model_dir() -> Path:
    return Path(os.getenv("LEXRAG_NLI_DIR", ".cache/nli"))


@dataclass
class Flag:
    sentence: str
    reason: str                # "number": a number or legal term no cited section has; "nli": not entailed
    score: float | None = None
    missing: tuple[str, ...] = ()


def download() -> Path:
    """Fetch the pinned model once and check it against its known hash."""
    from huggingface_hub import hf_hub_download

    d = model_dir()
    for f in (ONNX, "tokenizer.json"):
        hf_hub_download(REPO, f, revision=REVISION, local_dir=d)
    path = d / ONNX
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        path.unlink()
        raise RuntimeError(f"NLI model hash mismatch ({digest}); deleted it")
    return d


@lru_cache(maxsize=1)
def _model():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    d = model_dir()
    if not (d / ONNX).exists():
        download()
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    tok.enable_truncation(512)
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False          # free activation memory after each run instead of keeping the peak
    opts.intra_op_num_threads = min(os.cpu_count() or 1, 4)
    session = ort.InferenceSession(str(d / ONNX), sess_options=opts, providers=["CPUExecutionProvider"])
    return tok, session, {i.name for i in session.get_inputs()}


def entailment(premise: str, hypothesis: str) -> float:
    """P(entailment). One pair per run: the int8 model's scores would otherwise depend on the rest of the batch."""
    import numpy as np

    tok, session, names = _model()
    e = tok.encode(premise, hypothesis)
    feed = {"input_ids": np.array([e.ids], dtype=np.int64), "attention_mask": np.array([e.attention_mask], dtype=np.int64)}
    if "token_type_ids" in names:
        feed["token_type_ids"] = np.array([e.type_ids], dtype=np.int64)
    logits = session.run(None, feed)[0][0]
    p = np.exp(logits - logits.max())
    return float(p[ENTAILMENT] / p.sum())


def windows(text: str) -> list[str]:
    words = text.split()
    if len(words) <= WINDOW:
        return [text]
    return [" ".join(words[i:i + WINDOW]) for i in range(0, len(words) - WINDOW + STRIDE, STRIDE)]


def support(hypothesis: str, premises: list[str]) -> float:
    """Best entailment over every window of every premise: one passage that says it is enough."""
    return max((entailment(w, hypothesis) for p in premises for w in windows(p)), default=0.0)


_CLAUSE = re.compile(r"\s*;\s*|,\s+and\s+")


def parts(hypothesis: str, n_premises: int) -> list[str]:
    """What must each be supported. A sentence citing two sections often takes one half from each ("non-bailable [1],
    and punishable with ten years [2]"), and neither section alone entails the whole, so it is split at "; " and
    ", and ". Pieces under five words stay with the one before. Splitting every sentence caught more on the labelled
    set but doubled the false alarms, so one-section sentences are scored whole."""
    if n_premises < 2:
        return [hypothesis]
    out: list[str] = []
    for p in _CLAUSE.split(hypothesis):
        if out and len(p.split()) < 5:
            out[-1] += ", and " + p
        elif p:
            out.append(p)
    return out or [hypothesis]


def score(hypothesis: str, premises: list[str]) -> float:
    """The weakest part's support (see parts)."""
    return min(support(p, premises) for p in parts(hypothesis, len(premises)))


# Numbers that name something rather than claim something: "sections 249 or 250", "the Sanhita, 2023"
_NAMED = re.compile(r"\b(?:sub-)?(?:sections?|articles?|clauses?|schedules?)\s+((?:\d+[A-Z]*(?:\(\w+\))*(?:\s*(?:,|and|or|to)\s*)?)+)",
                    re.IGNORECASE)
_ACT_YEAR = re.compile(r"\b(?:Sanhita|Adhiniyam|Act|Code)\s*,?\s*((?:18|19|20)\d\d)\b")


def missing_facts(sentence: str, premises: list[str]) -> set[str]:
    """Numbers and legal terms in the sentence that none of the premises contains. A section the sentence names
    ("sections 249 or 250") is where to look, not something the section itself must say."""
    _, facts, _ = _claims(sentence)
    named = {n for m in _NAMED.finditer(sentence) for n in re.findall(r"\d+", m.group(1))}
    named |= set(_ACT_YEAR.findall(sentence))
    have = {w for p in premises for w, _, _ in _tokens(p)}
    return facts - named - have


def clean(sentence: str) -> str:
    return re.sub(r"\s*\[[\d, ]+\]", "", _LIST_MARK.sub("", sentence)).replace("**", "").strip()


def claims(answer: str, sources: list[str]) -> list[tuple[str, list[int]]]:
    """(sentence without its markers, source numbers it cites) for each cited sentence that claims something.
    sources[n-1] is the text of source [n]. Sentences without a marker are left to the coverage check."""
    out = []
    for m in SENTENCE.finditer(answer):
        sentence = m.group()
        cited = [n for n in markers_in(sentence) if 1 <= n <= len(sources)]
        hypothesis = clean(sentence)
        words, facts, _ = _claims(hypothesis)
        if not cited or hypothesis.endswith(":") or _NOT_A_CLAIM.search(hypothesis) or (len(words) < MIN_WORDS and not facts):
            continue
        out.append((hypothesis, cited))
    return out


def screen(answer: str, sources: list[str]) -> tuple[list[Flag], list[tuple[str, list[int]]], int]:
    """The checks that need no model: (sentences the number rule flags, sentences left for the model, sentences
    checked). The live site runs this on every answer and lets the reader's browser run the model on the rest."""
    flags, left = [], []
    found = claims(answer, sources)
    for hypothesis, cited in found:
        premises = [sources[n - 1] for n in cited]
        if any(quote_found(hypothesis, p) for p in premises):      # copied word for word: nothing to infer
            continue
        if missing := missing_facts(hypothesis, premises):
            flags.append(Flag(hypothesis, "number", missing=tuple(sorted(missing))))
        else:
            left.append((hypothesis, cited))
    return flags, left, len(found)


def check(answer: str, sources: list[str]) -> tuple[list[Flag], int]:
    """(flagged sentences, sentences checked): the number rule, then the model on what it passes."""
    flags, left, checked = screen(answer, sources)
    for hypothesis, cited in left:
        s = score(hypothesis, [sources[n - 1] for n in cited])
        if s < THRESHOLD:
            flags.append(Flag(hypothesis, "nli", round(s, 3)))
    return flags, checked


def judge(hypothesis: str, premises: list[str], threshold: float = THRESHOLD) -> Flag | None:
    """One sentence against the sections it cites. None = supported."""
    if any(quote_found(hypothesis, p) for p in premises):
        return None
    if missing := missing_facts(hypothesis, premises):
        return Flag(hypothesis, "number", missing=tuple(sorted(missing)))
    s = score(hypothesis, premises)
    return Flag(hypothesis, "nli", round(s, 3)) if s < threshold else None


def metrics(answer: str, sources: list[str]) -> dict[str, float]:
    """For the answer test: share of cited sentences flagged, and whether any was."""
    flags, checked = check(answer, sources)
    if not checked:
        return {}
    return {"nli_flagged": len(flags) / checked, "nli_any": float(bool(flags)),
            "nli_number": float(any(f.reason == "number" for f in flags))}


if __name__ == "__main__":     # python -m lexrag.generation.nli  → download the model (Docker build, CI)
    print(download())
