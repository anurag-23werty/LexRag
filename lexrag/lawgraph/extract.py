"""Links between provisions, read from the wording of the acts: "punishable under section 64" → bns/section-64.

No model is involved. A reference is kept only when the provision it names exists, and always with the words that make it.
References to other laws ("section 5 of the Companies Act, 2013") are recognised and left out.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from lexrag.ingestion.structure import Provision

OUR_ACTS = {
    "bns": r"Bharatiya Nyaya Sanhita",
    "bnss": r"Bharatiya Nagarik Suraksha Sanhita",
    "bsa": r"Bharatiya Sakshya Adhiniyam",
    "constitution": r"Constitution(?! \()",            # not "the Constitution (Ninth Amendment) Act"
}
_SUB = r"(?:\s?\(\w{1,5}\))*"
_NUM = rf"\d{{1,3}}(?:-?[A-Z]{{1,3}}(?![a-z]))?(?!\d){_SUB}"
_JOIN = r"(?:\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or|to)\s+)"
_BOTH = r"(?:\s*\((?:both inclusive|except|excluding|inclusive)[^)]*\))?"
_LIST = rf"{_NUM}{_BOTH}(?:{_JOIN}{_NUM}{_BOTH})*"
_UNIT = r"(?:sections?|articles?)"
# words that may stand between two references of one chain: "or punishable under", "sub-section (2) or clause (b) of"
_PART = r"(?:the\s+)?(?:first\s+|second\s+)?(?:sub-?\s?sections?|clauses?|sub-?clauses?|proviso|Explanation)(?:\s*(?:,|and|or|to)?\s*\(\w{1,5}\))*"
_BETWEEN = rf"(?:(?:punishable|described|specified|mentioned|referred to)\s+)?(?:(?:under|in)\s+)?(?:{_PART}(?:\s*(?:,|and|or)\s+{_PART})*\s+(?:of|to)\s+)?"
_CHAIN = re.compile(rf"\b{_UNIT}\s+{_LIST}(?:{_JOIN}{_BETWEEN}{_UNIT}\s+{_LIST})*", re.IGNORECASE)
_PIECE = re.compile(rf"\b({_UNIT})\s+({_LIST})", re.IGNORECASE)
_ONE = re.compile(r"(?P<to>\bto\s+)?(?<![\w(-])(?P<n>\d{1,3}(?:-?[A-Z]{1,3}(?![a-z]))?)")
_OURS = re.compile("|".join(rf"(?P<{a}>{p})" for a, p in OUR_ACTS.items()))
_OTHER = re.compile(r"(?:[A-Z][\w’'-]*[\s,]+(?:\([^)]*\)\s*)?(?:(?:of|and|the|for|to|in|on|from)\s+)*)*"
                    r"(?:Act|Code|Regulations?|Rules|Ordinance|Order)\b")
_TAIL = re.compile(r"\s*(?:\([^)]*\)\s*)?,?\s*(?:of|to|in|under)\s+(?P<det>the said|the|that|this|said)\s+(?P<name>.{0,140})", re.DOTALL)
_SCHEDULE = re.compile(r"\b(First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth|Eleventh|Twelfth) Schedule\b"
                       r"(?!\s+to\s+(?:the|that)\s+(?!Constitution))")
# "any of the following sections of the Bharatiya Nyaya Sanhita, 2023, namely:—" sets the act for the list after it
_NAMELY = re.compile(rf"\bsections of the (?P<name>{'|'.join(OUR_ACTS.values())}), \d{{4}}, namely\W*(?P<list>{_LIST})?", re.IGNORECASE)
_NAMELY_ENDS = re.compile(r", (?:shall|when|if)\b|; or\b|\. ")
MAX_RANGE = 60


@dataclass(frozen=True)
class Link:
    source: str
    target: str
    quote: str                 # the words that make the link
    broad: bool = False        # one of a long range ("sections 1 to 50"): true, but says little about the target


def _tail_act(text: str, end: int, named: str | None) -> str | None:
    """The act a reference belongs to, from the words after it. None: the provision's own act. 'other': another law."""
    if re.match(r"\s+thereof\b", text[end:]):
        return named
    m = _TAIL.match(text, end)
    if not m:
        return None
    det, name = m["det"].lower(), m["name"]
    if det == "this":
        return None
    if ours := _OURS.match(name):
        return ours.lastgroup
    if det != "the" and re.match(r"(?:Sanhita|Adhiniyam|Act|Code|Constitution|Regulation|Order)\b", name):
        return named or "other"
    return "other" if _OTHER.match(name) else None


def _named_before(text: str, pos: int) -> str | None:
    """The last law named before `pos`: what "that Sanhita" means."""
    last = None
    for m in re.finditer(rf"{_OURS.pattern}|(?P<other>\b(?:Act|Code), \d{{4}})", text[:pos]):
        last = m.lastgroup
    return last


def links_from(p: Provision, order: dict[str, int], refs: list[str]) -> list[Link]:
    text = re.sub(r"\s+", " ", p.text)
    found: dict[str, Link] = {}

    def add(target: str, start: int, end: int, broad: bool = False) -> None:
        if target in order and target != p.ref and (target not in found or (found[target].broad and not broad)):
            found[target] = Link(p.ref, target, text[start:end].strip(), broad)

    def numbers(listed: str, at: int, act: str, unit: str, quote_from: int | None = None) -> None:
        previous, start = None, at if quote_from is None else quote_from
        for one in _ONE.finditer(listed):
            ref, end = f"{act}/{unit}-{one['n'].replace('-', '').lower()}", at + one.end()
            span = order[ref] - order[previous] if one["to"] and previous in order and ref in order else 0
            if 0 < span <= MAX_RANGE:
                for inside in refs[order[previous]:order[ref] + 1]:
                    add(inside, start, end, broad=span > 5)
            else:
                add(ref, start, end)
            previous = ref

    lists: list[tuple[int, int, str]] = []             # stretches of text whose bare numbers belong to another act
    for m in _NAMELY.finditer(text):
        stop = _NAMELY_ENDS.search(text, m.end())
        act = _OURS.match(m["name"]).lastgroup
        lists.append((m.end("name"), stop.start() if stop else len(text), act))
        if m["list"]:                                  # "namely, 103, 105, 111": no word "section" before the numbers
            numbers(m["list"], m.start("list"), act, "section")

    excluded: set[str] = set()                         # "sections 206 to 223 (both inclusive but excluding section 209)"
    elsewhere: dict[str, str] = {}                     # number → act, for "the said section 316" and worked examples
    for chain in _CHAIN.finditer(text):
        act = (_tail_act(text, chain.end(), _named_before(text, chain.start()))
               or next((a for start, stop, a in lists if start <= chain.start() < stop), None))
        for m in re.finditer(r"\b(?:excluding|except) sections? (\d+[A-Z]*)", chain.group(0)):
            excluded.add(f"{act or p.act}/section-{m[1].lower()}")
        for piece in _PIECE.finditer(chain.group(0)):
            if re.search(r"\b(?:excluding|except)\s$", text[:chain.start() + piece.start()]):
                excluded.add(f"{act or p.act}/section-{_ONE.search(piece.group(2))['n'].lower()}")
                continue
            unit = "article" if piece.group(1).lower().startswith("a") else "section"
            first = _ONE.search(piece.group(2))["n"]
            said = elsewhere.get(first) if (
                re.search(r"\bsaid\b[^.;]{0,40}$", text[:chain.start()]) or "Illustration" in text[:chain.start()] or re.search(r"\bA is\b", text)) else None
            target_act = act or said or p.act
            if act:
                elsewhere[first] = act
            if target_act == "other" or (unit == "section" and target_act == "constitution"):
                continue                               # the Constitution has articles; a bare "section" is another law's
            numbers(piece.group(2), chain.start() + piece.start(2), "constitution" if unit == "article" else target_act,
                    unit, chain.start() + piece.start())
    if p.act == "constitution":
        for m in _SCHEDULE.finditer(text):
            add(f"constitution/schedule-{m[1].lower()}", m.start(), m.end())
    return [link for link in found.values() if link.target not in excluded]


def extract(provisions: list[Provision]) -> list[Link]:
    refs = list(dict.fromkeys(p.ref for p in provisions))
    order = {r: i for i, r in enumerate(refs)}
    out: list[Link] = []
    for p in provisions:
        if p.ref.startswith("bnss/schedule-first-"):   # the table: each entry classifies one BNS section
            target = f"bns/section-{p.number.partition('-')[2]}"
            if target in order:
                out.append(Link(p.ref, target, p.label))
            continue
        out += links_from(p, order, refs)
    return out
