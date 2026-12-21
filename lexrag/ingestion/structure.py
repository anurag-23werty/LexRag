"""Statute structure detection: cleaned pages → Provisions (Preamble / Article / Section / Schedule)
with their Part and Chapter. Provisions are the unit for citations and for structure-aware chunking.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path

from lexrag.ingestion.parsers import Page, clean_amendment_markers, clean_page, read_pdf
from lexrag.labels import schedule_label


@dataclass(frozen=True)
class ActSpec:
    act: str
    title: str
    unit: str                 # 'article' | 'section'
    body_start: str           # regex identifying the first body page (last match wins unless first_match)
    last_number: int          # highest provision number, used to detect where schedules start
    first_match: bool = False
    inline_titles: bool = False   # Constitution: "21. Title.—text"; others: title on the line(s) before
    keep_schedules: bool = False
    footnotes: bool = False


ACTS: dict[str, ActSpec] = {
    "constitution": ActSpec("constitution", "The Constitution of India", "article", r"WE, THE PEOPLE OF INDIA",
                            395, first_match=True, inline_titles=True, keep_schedules=True, footnotes=True),
    "bns": ActSpec("bns", "The Bharatiya Nyaya Sanhita, 2023", "section",
                   r"may be called the Bharatiya Nyaya Sanhita", 358),
    "bnss": ActSpec("bnss", "The Bharatiya Nagarik Suraksha Sanhita, 2023", "section",
                    r"may be called the Bharatiya Nagarik", 531),
    "bsa": ActSpec("bsa", "The Bharatiya Sakshya Adhiniyam, 2023", "section",
                   r"may be called the Bharatiya Sakshya", 170),
}


@dataclass
class Provision:
    act: str
    kind: str                 # 'preamble' | 'article' | 'section' | 'schedule'
    number: str               # '21', '21A', '103', 'first' (schedule), 'preamble'
    title: str
    text: str
    page_start: int
    page_end: int
    part: str | None = None
    part_title: str | None = None
    chapter: str | None = None
    chapter_title: str | None = None
    lines: list[str] = field(default_factory=list, repr=False)
    table: bool = False       # a row of the BNSS First Schedule: searched only when the question calls for it

    @property
    def ref(self) -> str:
        """Stable citation key, e.g. 'constitution/article-21', 'bns/section-103'."""
        return f"{self.act}/{self.kind}-{self.number.lower()}" if self.kind != "preamble" else f"{self.act}/preamble"

    @property
    def structure_path(self) -> str:
        parts = [self.act]
        if self.part:
            parts.append(f"part-{self.part}")
        if self.chapter:
            parts.append(f"chapter-{self.chapter}")
        parts.append(self.ref.split("/", 1)[1])
        return "/".join(parts)

    @property
    def label(self) -> str:
        """Human citation label: 'Article 21', 'Section 103', 'Preamble', 'First Schedule'."""
        if self.kind == "preamble":
            return "Preamble"
        if self.kind == "schedule":
            return schedule_label(self.number)
        return f"{self.kind.title()} {self.number}"


# --- regexes ---------------------------------------------------------------------------------------------
_PART = re.compile(r"^PART\s+([IVXLC]+[A-Z]?)\.?$")
_CHAPTER = re.compile(r"^CHAPTER\s+([IVXLC]+[A-Z]?)\.?\s*(?:[—–-]+\s*(.+))?$")
_NUM = re.compile(r"^(?:\d{1,3}\*?\[)*(\d{1,3})([A-Z]{0,3})\.\s*(.*)$")
_AMEND_PREFIX = re.compile(r"^(?:\d{1,3}\*?\[)+")
_SCHEDULE = re.compile(
    r"^(?:THE\s+)?(FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH)?"
    r"\s*SCHEDULE\.?$"
)
_ORDINALS = ["", "FIRST", "SECOND", "THIRD", "FOURTH", "FIFTH", "SIXTH", "SEVENTH", "EIGHTH", "NINTH", "TENTH",
             "ELEVENTH", "TWELFTH"]
_STOP = re.compile(r"^APPENDIX\b")
_GROUP_HEADING = re.compile(r"^[A-Z]\.\s*[—–-]")          # BNSS "A.—Summons"
_KEEP_NEWLINE_BEFORE = re.compile(r"^(\(|Explanation|Provided|Illustration|Exception|[a-z]\)|\d+\)|“|\")")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _join_lines(lines: list[str]) -> str:
    """Re-flow PDF lines into paragraphs, keeping breaks before sub-clauses, provisos and explanations."""
    out: list[str] = []
    for ln in lines:
        if out and not _KEEP_NEWLINE_BEFORE.match(ln):
            prev = out[-1]
            out[-1] = prev[:-1] + ln if prev.endswith("-") and not prev.endswith(" -") else prev + " " + ln
        else:
            out.append(ln)
    return "\n".join(out)


# --- table of contents (titles for acts whose body has titles in the margin) ------------------------------
def parse_toc(pages: list[Page], body_start_idx: int) -> dict[str, str]:
    titles: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []

    def flush():
        if current and current not in titles and buf:
            titles[current] = " ".join(buf).strip().rstrip(".")

    for page in pages[:body_start_idx]:
        for ln in clean_page(page.text).splitlines():
            m = re.match(r"^(\d{1,3}[A-Z]?)\.\s*(.*)$", ln)
            if m:
                flush()
                current, buf = m.group(1), ([m.group(2)] if m.group(2) else [])
            elif current and not (_CHAPTER.match(ln) or _PART.match(ln) or ln.isupper()):
                buf.append(ln)
                if ln.endswith("."):
                    flush()
                    current, buf = None, []
            else:
                flush()
                current, buf = None, []
    flush()
    return titles


# --- main parser --------------------------------------------------------------------------------------------
def _find_body_start(pages: list[Page], spec: ActSpec) -> int:
    hits = [i for i, p in enumerate(pages) if re.search(spec.body_start, p.text)]
    if not hits:
        raise ValueError(f"Body start not found for {spec.act}")
    return hits[0] if spec.first_match else hits[-1]


def _strip_trailing_headings(lines: list[str], next_title: str | None) -> list[str]:
    """Remove heading lines that PDF order puts at the end of the previous provision:
    the next provision's marginal title, group headings ('Right to Equality'), 'A.—Summons'."""
    lines = list(lines)
    if next_title:
        target = _norm(next_title)
        best_k, best_ratio = 0, 0.0
        for k in range(1, min(5, len(lines)) + 1):
            tail = _norm(" ".join(lines[-k:]))
            ratio = difflib.SequenceMatcher(None, tail, target).ratio()
            if ratio > best_ratio:
                best_k, best_ratio = k, ratio
        if best_ratio >= 0.85:
            lines = lines[:-best_k]
    while len(lines) >= 2:
        last, prev = lines[-1], lines[-2]
        short_heading = len(last) < 70 and not re.search(r"[.;:,—–-]$", last) and re.search(r"[.;:—]$", prev)
        if short_heading or _GROUP_HEADING.match(last):
            lines.pop()
        else:
            break
    return lines


def parse_statute(path: str | Path, act: str) -> list[Provision]:
    provisions = _parse_text(path, act)
    if act == "bnss":
        from lexrag.ingestion.first_schedule import parse_first_schedule

        provisions += parse_first_schedule(path)
    return provisions


def _parse_text(path: str | Path, act: str) -> list[Provision]:
    spec = ACTS[act]
    pages = read_pdf(path, drop_small_print=spec.footnotes)
    start = _find_body_start(pages, spec)
    toc = {} if spec.inline_titles else parse_toc(pages, start)

    provisions: list[Provision] = []
    part = part_title = chapter = chapter_title = None
    cur: Provision | None = None
    cur_key: tuple[int, str] = (0, "")
    pending_title_for: str | None = None   # expecting a PART/CHAPTER title on the next line
    in_schedules = False
    last_sched = -1

    def close(next_title: str | None = None):
        if cur is None:
            return
        cur.lines = _strip_trailing_headings(cur.lines, next_title)
        provisions.append(cur)

    for page in pages[start:]:
        for ln in clean_page(page.text).splitlines():
            if _STOP.match(ln):
                close()
                return _finalise(provisions)

            if pending_title_for:
                if pending_title_for == "part":
                    part_title = ln.title()
                else:
                    chapter_title = ln.title()
                pending_title_for = None
                continue

            sched = _SCHEDULE.match(_AMEND_PREFIX.sub("", ln))
            if sched and cur_key[0] >= spec.last_number and _ORDINALS.index(sched.group(1) or "") > last_sched:
                close()
                if not spec.keep_schedules:
                    return _finalise(provisions)
                in_schedules = True
                last_sched = _ORDINALS.index(sched.group(1) or "")
                name = (sched.group(1) or "the").lower()
                cur = Provision(act, "schedule", name, f"{name.title()} Schedule", "", page.number, page.number)
                continue
            if in_schedules:
                if cur is not None:
                    cur.lines.append(ln)
                    cur.page_end = page.number
                continue

            heading = _AMEND_PREFIX.sub("", ln)
            if m := _PART.match(heading):
                part, part_title, chapter, chapter_title = m.group(1), None, None, None
                pending_title_for = "part"
                continue
            if m := _CHAPTER.match(heading):
                chapter = m.group(1)
                if m.group(2):
                    chapter_title = m.group(2).strip().rstrip(".").title()
                else:
                    pending_title_for = "chapter"
                continue

            if cur is None and act == "constitution" and ln.startswith("PREAMBLE"):
                cur = Provision(act, "preamble", "preamble", "Preamble", "", page.number, page.number)
                continue

            m = _NUM.match(ln)
            if m:
                n, suf, rest = int(m.group(1)), m.group(2), _AMEND_PREFIX.sub("", m.group(3))
                key = (n, suf)  # string order matches statute order: '' < 'A' < 'AA' < 'AB' < 'B'
                same = key == cur_key
                in_window = (n == cur_key[0] and key[1] > cur_key[1]) or (cur_key[0] < n <= cur_key[0] + 3)
                looks_like_start = bool(re.match(r"^(\(\d|\([a-z]\)|\[|[A-Z“\"'])", rest)) or (spec.inline_titles and not rest)
                if same and cur is not None and act != "constitution":
                    # BSA prints "22. Title." then "22. (1) text": drop the duplicated heading line.
                    cur.lines = []
                    cur.lines.append(rest)
                    continue
                if in_window and looks_like_start:
                    number = f"{n}{suf}"
                    title = toc.get(number, "")
                    close(next_title=title or None)
                    cur = Provision(act, spec.unit, number, title, "", page.number, page.number,
                                    part, part_title, chapter, chapter_title)
                    cur_key = key
                    if rest:
                        cur.lines.append(rest)       # Constitution: title split off in _finalise (may span lines)
                    continue

            if cur is not None:
                cur.lines.append(ln)
                cur.page_end = page.number

    close()
    return _finalise(provisions)


def _finalise(provisions: list[Provision]) -> list[Provision]:
    for p in provisions:
        text = _join_lines(p.lines)
        text = clean_amendment_markers(text).strip()
        if p.kind == "article" and not p.title:
            # "Protection of life and personal liberty.—No person shall ..." → title + body
            # separators seen in the PDF: '.—', '.––', '.-'
            m = re.match(r"^\[?(.+?)\.?\]?\.?(?:—|––|(?<=\.)-)\s*(.*)$", text, flags=re.DOTALL)
            if m and len(m.group(1)) < 250:
                p.title, text = m.group(1).strip(" .[]"), m.group(2).strip()
        p.text = text
        p.lines = []
    return provisions


if __name__ == "__main__":
    import sys

    act = sys.argv[1]
    provs = parse_statute(f"data/corpus/{act}.pdf", act)
    kinds: dict[str, int] = {}
    for p in provs:
        kinds[p.kind] = kinds.get(p.kind, 0) + 1
    print(act, len(provs), kinds)
    for p in provs[:3] + provs[-3:]:
        print(f"--- {p.label} | {p.title} | {p.structure_path} | pp.{p.page_start}-{p.page_end}\n{p.text[:300]}")
