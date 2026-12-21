"""The First Schedule of the BNSS: for every BNS offence, whether police may arrest without a warrant (cognizable),
whether it is bailable, and which court tries it.

It is a ruled table 76 pages long, so it is read cell by cell instead of as running text. Each BNS section becomes one
provision, 'bnss/schedule-first-303', holding a line per row. The column names are repeated on every line, so a quote
such as "Bailable or non-bailable: Non-bailable" means something on its own.

The table's punishment column is left out. Note 1 says it does not state the punishment the BNS prescribes, and it can
mislead: for theft it gives only the range for a second conviction.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from lexrag.ingestion.structure import Provision

NOTES = "first-notes"            # the explanatory notes before the table: what "cognizable" means
OTHER_LAWS = "first-other"       # Part II: offences against laws other than the BNS
_WORD = re.compile(r"[a-z]+")


def _rows(pdf, start: int, end: int) -> Iterator[tuple[int, list[list[str]]]]:
    """(page number, cells); a cell is its list of printed lines. Characters are assigned by position."""
    for i in range(start, end):
        page = pdf[i]
        lines = [[ch for span in line["spans"] for ch in span["chars"]]
                 for block in page.get_text("rawdict")["blocks"] for line in block.get("lines", [])]
        for table in page.find_tables().tables:
            for row in table.rows:
                cells = []
                for box in row.cells:
                    if box is None:                      # a stray ruling splits some cells in two; the spare is None
                        continue
                    x0, y0, x1, y1 = box
                    text = ("".join(c["c"] for c in line
                                    if x0 <= (c["bbox"][0] + c["bbox"][2]) / 2 <= x1
                                    and y0 <= (c["bbox"][1] + c["bbox"][3]) / 2 <= y1) for line in lines)
                    cells.append([t for t in text if t.strip()])
                yield i + 1, cells


def _reflow(lines: list[str], known: set[str]) -> str:
    """Join printed lines. Narrow columns break words without a hyphen ("cognizabl|e") and also drop the space
    between whole words ("of|the"), so the act's own vocabulary decides which it was."""
    out = ""
    for line in lines:
        if out and not out[-1].isspace() and not line[0].isspace():
            a, b = re.search(r"[A-Za-z]*$", out).group().lower(), re.match(r"[A-Za-z]*", line).group().lower()
            one_word = not a or not b or (a + b) in known or a not in known
            out += "" if one_word else " "
        out += line
    out = re.sub(r"\s+", " ", out).strip()
    out = re.sub(r"([a-z]+)- ([a-z]+)", lambda m: "".join(m.groups()) if "".join(m.groups()) in known else m.group(), out)
    return re.sub(r"\s+([,.;:)])", r"\1", re.sub(r"\b([Nn]on)- ", r"\1-", out))


def parse_first_schedule(path: str | Path) -> list[Provision]:
    import pymupdf

    with pymupdf.open(path) as pdf:
        texts = [p.get_text() for p in pdf]
        start = next(i for i, t in enumerate(texts) if "THE FIRST SCHEDULE" in t and "EXPLANATORY NOTES" in t)
        end = next(i for i, t in enumerate(texts) if i > start and re.search(r"(?m)^\s*THE SECOND SCHEDULE", t))
        known = {w for t in texts[:start] for w in _WORD.findall(t.lower())}
        bns = Path(path).with_name("bns.pdf")            # the offences are named in the BNS's own words
        if bns.exists():
            with pymupdf.open(bns) as other_act:
                known |= {w for p in other_act for w in _WORD.findall(p.get_text().lower())}
        raw = list(_rows(pdf, start, end))

    rows: list[tuple[int, list[list[str]]]] = []
    page = None
    for number, cells in raw:
        first_on_page, page = number != page, number
        if not any(cells):
            continue
        # an entry that runs over the page: no section number, and at least one of the last three columns is empty
        if first_on_page and rows and len(cells) == 6 and not cells[0] and not all(cells[3:]):
            rows[-1] = (rows[-1][0], [a + b for a, b in zip(rows[-1][1], cells, strict=True)])
        else:
            rows.append((number, cells))

    def provision(number: str, text: str, first: int, last: int) -> Provision:
        return Provision("bnss", "schedule", number, "", text, first, last, table=True)

    notes = re.search(r"EXPLANATORY NOTES:(.*?)I\.\s*[—–-]", texts[start], re.DOTALL).group(1)
    out = [provision(NOTES, re.sub(r" (?=\(\d\) )", "\n", " ".join(notes.split())).replace("non- cog", "non-cog"),
                     start + 1, start + 1)]
    other: list[str] = []
    section = ""
    for number, cells in rows:
        col = [_reflow(c, known) for c in cells]
        if len(col) == 4:                                # Part II has no section numbers
            if col[0] not in ("Offence", "1"):
                other.append(f"Offences against other laws. {col[0]} Cognizable or non-cognizable: {col[1]} "
                             f"Bailable or non-bailable: {col[2]} Triable by: {col[3]}")
                last_page = number
            continue
        if col[0] in ("Section", "1"):
            continue
        section = col[0].replace(" ", "") or section     # a blank first column repeats the section above
        base = re.match(r"\d+", section)
        if base and out[-1].number != f"first-{base.group()}":
            out.append(provision(f"first-{base.group()}", "", number, number))
        cur = out[-1]
        line = f"Section {section}, BNS: {col[1]}"
        if any(col[2:]):
            line += (f" Cognizable or non-cognizable: {col[3]} "
                     f"Bailable or non-bailable: {col[4]} Triable by: {col[5]}")
        cur.text = f"{cur.text}\n{line}" if cur.text else line
        cur.page_end = number
    out.append(provision(OTHER_LAWS, "\n".join(other), last_page, last_page))
    return out
