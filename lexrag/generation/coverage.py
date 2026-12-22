"""Find the sentences of an answer that no citation covers.

The quote check proves that every quote is real. It says nothing about a sentence that has no quote at all, such as
"... twenty-four hours [1]. A magistrate may then allow fifteen days." For each one, this looks for the passage of the
sources it was taken from and cites it word for word. What can't be matched is returned, so the site can mark it.

No model is involved. A match needs nearly all of the sentence's words close together in one source, every number in the
sentence, and "not" in both or in neither. That can still miss a changed meaning, so the bar is set high: a
needless warning is better than a wrong citation.
"""
from __future__ import annotations

import re

from lexrag.generation.citation_check import SENTENCE, _segments, label_for_ref, markers_in
from lexrag.model.models import Citation
from lexrag.retrieval.types import RetrievedChunk

MATCH = 0.8               # share of a sentence's words that must be in the passage
WINDOW = 90               # passage length, in words
QUOTE_WORDS = 40
IN_QUOTE = 0.5            # share that must be in the quoted words themselves

_NOT_A_CLAIM = re.compile(r"\b(?:sources?|provided (?:text|material|sections?)|passages?)\b.*\b(?:not|no|nothing|silent)\b"
                          r"|\bnot (?:covered|addressed|stated|mentioned|specified)\b", re.IGNORECASE | re.DOTALL)
_NEGATION = {"not", "no", "nor", "never", "neither", "cannot", "without", "unless", "except"}
_PLAIN_NOT = {"not", "no", "nor", "never", "neither", "cannot", "nothing"}
_MEASURE = re.compile(r"\b(?:not|no) (?:be )?(?:less|more|exceed\w*|below|later|earlier|under)\b", re.IGNORECASE)   # "not less than"
_LIST_MARK = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
_STOP = frozenset(re.findall(r"\w+", """a an the of to in on at by for from with and or as is are was were be been being it its
this that these those which who whom whose what when where if then than there their they them he she his her you your we
our i may can shall will would should could must might do does did has have had any all each such other also only under
upon into about after before between both either while however therefore thus so yes but up per via generally states state says
section article act"""))
_UNITS = {w: n for n, w in enumerate(re.findall(r"\w+", """one two three four five six seven eight nine ten eleven twelve
thirteen fourteen fifteen sixteen seventeen eighteen nineteen"""), 1)}
_TENS = {w: 10 * n for n, w in enumerate(re.findall(r"\w+", "twenty thirty forty fifty sixty seventy eighty ninety"), 2)}
_SCALE = {"hundred": 100, "thousand": 1000, "lakh": 100_000, "lakhs": 100_000, "crore": 10_000_000, "crores": 10_000_000}
_WORD = re.compile(r"\d[\d,]*|\bnon[-‐‑–\s]+[^\W\d_]+|[^\W\d_]+")
# Column names in the First Schedule. They hold both answers, so they must not count as saying either.
_COLUMN = re.compile(r"(?:Cognizable or non-cognizable|Bailable or non-bailable):")
_EXACT = {"bailabl", "nonbailabl", "cognizabl", "noncognizabl"}        # held to the same rule as numbers


def _stem(w: str) -> str:
    for end in ("ing", "ied", "ies", "ed", "es", "s", "e"):
        if w.endswith(end) and len(w) - len(end) >= 4:
            return w[: -len(end)]
    return w


def _tokens(text: str) -> list[tuple[str, int, int]]:
    """(word, start, end). "twenty-four", "twenty four" and "24" are the same word."""
    out: list[tuple[str, int, int]] = []
    tens = None
    text = _COLUMN.sub(lambda m: " " * len(m.group()), text)           # same length, so positions stay right
    for m in _WORD.finditer(text.lower()):
        w = m.group()
        if w.startswith("non") and not w.isalpha():
            w = "non" + _WORD.findall(w[3:])[0]                        # "non-bailable" is one word
        if w in _SCALE and out and out[-1][0].isdigit():               # "five thousand" is 5000, as is "5,000"
            out[-1] = (str(int(out[-1][0]) * _SCALE[w]), out[-1][1], m.end())
            tens = None
            continue
        if w in _TENS:
            tens, w = _TENS[w], str(_TENS[w])
        elif w in _UNITS:
            if tens and _UNITS[w] < 10:
                out[-1] = (str(tens + _UNITS[w]), out[-1][1], m.end())
                tens = None
                continue
            tens, w = None, str(_UNITS[w])
        else:
            tens, w = None, w.replace(",", "") if w[0].isdigit() else _stem(w)
        out.append((w, m.start(), m.end()))
    return out


def _claims(sentence: str) -> tuple[set[str], set[str], bool]:
    """(words, facts that must match exactly, negated). "one" is usually a pronoun or an article,
    so it is not held to the number rule."""
    raw = [w for w, _, _ in _tokens(_MEASURE.sub(" ", re.sub(r"\[[\d, ]+\]|\*\*", " ", sentence)))]
    words = {w for w in raw if w not in _STOP and w not in _NEGATION and (len(w) > 2 or w.isdigit())}
    return words, {w for w in words if (w.isdigit() and w != "1") or w in _EXACT}, bool(_NEGATION & set(raw))


def _best(sentence: str, sources: list[RetrievedChunk], prefer: set[int]) -> tuple[int, str | None, str] | None:
    """(source number, ref, quote) of the passage this sentence restates."""
    words, numbers, negated = _claims(sentence)
    # the section named in a sentence is where to look, not something the passage itself must say
    named = {n for n in re.findall(r"\b(?:section|article)s?\s+(\d+)", sentence, re.IGNORECASE)}
    words, numbers = words - named, numbers - named
    if len(words) < 3:
        return None
    best: tuple[float, int, str | None, str] | None = None
    for n, chunk in enumerate(sources, 1):
        for ref, text in _segments(chunk):
            toks = _tokens(text)
            for at in range(0, max(len(toks) - WINDOW // 2, 1), WINDOW // 6):
                window = toks[at:at + WINDOW]
                have = {w for w, _, _ in window}
                share = len(words & have) / len(words)
                score = share + (0.05 if n in prefer else 0)
                if share < MATCH or not numbers <= have or (best and score <= best[0]):
                    continue
                quote = _quote(text, window, words, len(sentence.split()))
                inside = {w for w, _, _ in _tokens(_MEASURE.sub(" ", quote))}
                says_not = bool((_NEGATION if negated else _PLAIN_NOT) & inside)
                if says_not == negated and len(words & inside) >= IN_QUOTE * len(words):
                    best = (score, n, ref, quote)
    return best and best[1:]


def _quote(text: str, window: list[tuple[str, int, int]], words: set[str], length: int) -> str:
    """The run of words in the passage, QUOTE_WORDS long or as long as the sentence, that holds most
    of the sentence."""
    size = min(max(QUOTE_WORDS, length), len(window))
    i = max(range(len(window) - size + 1), key=lambda k: len(words & {w for w, _, _ in window[k:k + size]}))
    run = window[i:i + size]
    hits = [k for k, (w, _, _) in enumerate(run) if w in words]
    first, last = hits[0], hits[-1]
    if last - first < 2:
        first, last = 0, len(run) - 1
    quote = text[run[first][1]:run[last][2]]
    # don't open with the tail of the sentence before: "theft. (2) Whoever commits theft ..."
    hits_in = lambda t: len(words & {w for w, _, _ in _tokens(t)})
    for b in reversed(list(re.finditer(r"(?:[.;:]\s+|\n)(?:\(\w+\)\s*)?", quote))):
        if hits_in(quote[b.end():]) >= 0.9 * hits_in(quote):
            quote = quote[b.end():]
            break
    return " ".join(quote.split())


def cover(answer: str, citations: list[Citation], sources: list[RetrievedChunk]) -> tuple[str, list[Citation], list[str]]:
    """(answer with markers added, citations with quotes added, sentences nothing covers)."""
    added: list[Citation] = []
    uncited: list[str] = []
    cited = {c.marker for c in citations}
    out: list[str] = []
    end = 0
    for m in SENTENCE.finditer(answer):
        out.append(answer[end:m.start()])
        end = m.end()
        sentence = m.group()
        out.append(sentence)
        bare = _LIST_MARK.sub("", sentence).strip()
        words, numbers, _ = _claims(bare)
        if (markers_in(bare) or bare.endswith(":") or _NOT_A_CLAIM.search(bare)
                or (len(words) < 3 and not numbers)):             # "Yes.", "1.", "The rules are:"
            continue
        found = _best(bare, sources, cited)
        if not found:
            uncited.append(bare.replace("**", ""))
            continue
        n, ref, quote = found
        added.append(Citation(marker=n, chunk_id=sources[n - 1].id, act=sources[n - 1].act,
                              reference=label_for_ref(ref), ref=ref, quote=quote))
        body = sentence.rstrip()
        stop = len(body.rstrip(".;!?"))
        out[-1] = f"{body[:stop]} [{n}]{body[stop:]}{sentence[len(body):]}"
    out.append(answer[end:])
    seen = {(c.marker, c.quote) for c in citations}
    fresh = [c for c in added if (c.marker, c.quote) not in seen and not seen.add((c.marker, c.quote))]
    return "".join(out), citations + fresh, uncited
