"""Exact lookups that similarity search can miss.

Sections by number   "What does section 303 of the BNS say?" fetches section 303 itself.
First Schedule       "Is theft bailable?" searches the BNSS table of offences as well as the acts. The table stays out of
                     every other search: its 290 short, near-identical entries would crowd out the sections themselves.
"""
from __future__ import annotations

import re

from sqlalchemy import text

from lexrag.db.session import get_engine
from lexrag.retrieval.types import CHUNK_COLUMNS, RetrievedChunk, row_to_chunk

MAX_NAMED = 4                    # provisions fetched by number for one question
MAX_ENTRIES = 3
PARTS = 2                        # pieces kept of a long named provision

_ACTS = {
    "bns": r"bns|bharatiya nyaya sanhita|nyaya sanhita",
    "bnss": r"bnss|bharatiya nagarik suraksha sanhita|nagarik suraksha sanhita",
    "bsa": r"bsa|bharatiya sakshya adhiniyam|sakshya adhiniyam",
    "constitution": r"constitution",
}
_OURS = re.compile("|".join(rf"(?P<{a}>\b(?:{p})\b)" for a, p in _ACTS.items()), re.IGNORECASE)
# Numbers from repealed or other laws mean something else in these acts: IPC 302 is murder, BNS 302 is not.
_OTHER_LAW = re.compile(r"\b(?:ipc|i\.p\.c|crpc|cr\.?\s?p\.?c|cpc|penal code|code of (?:criminal|civil) procedure|evidence act"
                        r"|(?:[A-Z][\w&-]*\s+)+(?:act|code|rules)|act,? (?:18|19|20)\d\d)\b", re.IGNORECASE)
_NUMBER = r"\d{1,3}(?!\d)(?:[A-Z]{1,2}\b)?(?:\s?\(\w{1,4}\))*"
_NAMED = re.compile(rf"\b(?P<unit>sections?|secs?\.?|ss?\.|u/s|articles?|arts?\.)\s*(?P<nums>{_NUMBER}"
                    rf"(?:\s*(?:,|and|or|&|to|/|,\s*and)\s*{_NUMBER})*)", re.IGNORECASE)
_SHORT = re.compile(rf"\b(?P<act>bnss|bns|bsa)\s*,?\s*(?P<nums>{_NUMBER})", re.IGNORECASE)       # "BNS 303"
_SCHEDULE = re.compile(r"\b(?:non-?\s?)?(?:bailable|cogni[sz]able)\b|\bwithout (?:a |any )?warrant\b"
                       r"|\b(?:which|what) (?:court|magistrate)\b|\btriable\b|\b(?:first|1st) schedule\b", re.IGNORECASE)
_BAIL = re.compile(r"\bbail\b", re.IGNORECASE)


def named_refs(question: str) -> tuple[list[str], list[str]]:
    """(certain, possible): provisions the question names by number. Possible: a section number without its act, so
    the same number in each of the three acts."""
    certain: list[str] = []
    possible: list[str] = []

    def add(act: str | None, unit: str, nums: str) -> None:
        for n in re.findall(r"(?<![\w(])\d{1,3}(?:[A-Za-z]{1,2}\b)?", nums):
            if act:
                certain.append(f"{act}/{unit}-{n.lower()}")
            else:
                possible.extend(f"{a}/section-{n.lower()}" for a in ("bns", "bnss", "bsa"))

    whole = [a.lastgroup for a in _OURS.finditer(question) if a.lastgroup != "constitution"]
    for m in _NAMED.finditer(question):
        if m["unit"].lower().startswith("a"):
            add("constitution", "article", m["nums"])
            continue
        # the act usually follows ("section 303 of the BNS", "section 420 IPC"); look there first, then just before
        after = re.split(r"[.?!;]|\b(?:and|or|vs?|versus)\b", question[m.end():m.end() + 60])[0]
        before = question[max(0, m.start() - 25):m.start()]
        ours, other = _OURS.search(after), _OTHER_LAW.search(after)
        if other and not (ours and ours.start() <= other.start()):
            continue
        ours = ours or _OURS.search(before)
        if ours:
            # people say "section 3 of the Constitution" for Article 3
            add(ours.lastgroup, "article" if ours.lastgroup == "constitution" else "section", m["nums"])
        elif len(set(whole)) == 1:
            add(whole[0], "section", m["nums"])
        elif not _OTHER_LAW.search(question):
            add(None, "section", m["nums"])
    for m in _SHORT.finditer(question):
        add(m["act"].lower(), "section", m["nums"])
    certain = list(dict.fromkeys(certain))
    return certain[:MAX_NAMED], [r for r in dict.fromkeys(possible) if r not in certain][:6]


def needs_schedule(question: str) -> bool:
    """The question is about whether an offence is bailable or cognizable, or which court tries it."""
    return bool(_SCHEDULE.search(question))


def may_need_schedule(question: str) -> bool:
    return needs_schedule(question) or bool(_BAIL.search(question))


def schedule_ref(ref: str) -> str | None:
    """'bns/section-303' → 'bnss/schedule-first-303'."""
    act, _, rest = ref.partition("/section-")
    return f"bnss/schedule-first-{rest}" if act == "bns" and rest.isdigit() else None


def fetch(refs: list[str], index_version: str) -> dict[str, list[RetrievedChunk]]:
    """Whole provisions by citation key, in reading order. Law only: uploads have no such keys and are never read."""
    if not refs:
        return {}
    with get_engine().connect() as conn:
        rows = conn.execute(text(f"""
            SELECT {CHUNK_COLUMNS} FROM chunks c
            WHERE c.index_version = :v AND c.refs && CAST(:refs AS text[]) AND c.parent_id IS NULL
              AND c.document_id IN (SELECT id FROM documents WHERE session_id IS NULL)
            ORDER BY c.ordinal"""), {"v": index_version, "refs": refs}).all()
    found: dict[str, list[RetrievedChunk]] = {}
    for chunk in map(row_to_chunk, rows):
        for r in chunk.refs:
            if r in refs:
                found.setdefault(r, []).append(chunk)
    return found


def is_table(c: RetrievedChunk) -> bool:
    return bool(c.refs) and c.refs[0].startswith("bnss/schedule-first-")


def place(question: str, ranked: list[RetrievedChunk], index_version: str, final_k: int) -> list[RetrievedChunk]:
    """Make sure the model sees what the question names, without pushing down what search ranked best.

    Named sections go second: a section is often named only in passing ("the costs under section 158"), and then the
    best search result is the answer. Schedule entries (a line or two each) come last, on top of the `final_k` sections.
    """
    certain, possible = named_refs(question)
    in_results = {r for c in ranked for r in c.refs}
    # "section 303" without an act: if search already found one of the three, that is the one meant
    likely = [r for r in possible if r in in_results]
    named = certain + (likely or possible)
    entries = [e for r in named if (e := schedule_ref(r))] if may_need_schedule(question) else []
    if needs_schedule(question) and not entries:       # "is theft bailable?": the entry for the BNS section search found
        entries = [e for c in ranked for r in c.refs[:1] if (e := schedule_ref(r))][:1]
    by_ref = fetch([*named, *entries], index_version)
    sections, tables = [c for c in ranked if not is_table(c)], [c for c in ranked if is_table(c)]

    def parts(ref: str, n: int) -> list[RetrievedChunk]:
        have = [c for c in sections if ref in c.refs]                  # the parts search already picked
        return (have + [c for c in by_ref.get(ref, []) if c.id not in {x.id for x in have}])[:n]

    sure = [c for r in certain + likely for c in parts(r, PARTS)]
    unsure = [] if likely else [c for r in possible for c in parts(r, 1)]
    out = _unique(sections[:1] + sure + sections[1:2] + unsure + sections[2:])[:final_k]
    linked = [c for e in entries for c in by_ref.get(e, [])]
    return out + _unique(linked if named and linked else linked + tables)[:MAX_ENTRIES]


def _unique(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    return list({c.id: c for c in chunks}.values())
