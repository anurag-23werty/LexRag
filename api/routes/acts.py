"""Read the law itself: contents of each act, and one full provision with its neighbours.

Built from the parent passages the search index already stores, so it needs no extra tables. Uploads never appear:
only documents without a session are read.
"""
from __future__ import annotations

import re
import time

from fastapi import APIRouter, HTTPException
from sqlalchemy import text

from lexrag.db.session import get_engine
from lexrag.generation.citation_check import label_for_ref
from lexrag.lawgraph.store import neighbours

router = APIRouter(prefix="/acts")
ACTS = ("constitution", "bns", "bnss", "bsa")
_PART = re.compile(r" \(part \d+ of \d+\)$")


def join_parts(parts: list[str]) -> str:
    """Long provisions are stored in pieces; pieces cut mid-clause repeat up to ~150 characters."""
    body = ""
    for p in parts:
        overlap = next((n for n in range(min(len(body), len(p), 200), 19, -1) if body.endswith(p[:n])), 0)
        body = body + p[overlap:] if overlap else (f"{body}\n{p}" if body else p)
    return body


# The PDF parser keeps only the first line of a heading. These are the full titles of the ones it cut short.
_FULL = {
    "bns": {
        "Chapter VIII": "Of offences relating to the Army, Navy and Air Force",
        "Chapter X": "Of offences relating to coin, currency-notes, bank-notes, and Government stamps",
        "Chapter XIII": "Of contempts of the lawful authority of public servants",
        "Chapter XIV": "Of false evidence and offences against public justice",
        "Chapter XV": "Of offences affecting the public health, safety, convenience, decency and morals",
        "Chapter XVIII": "Of offences relating to documents and to property marks",
        "Chapter XIX": "Of criminal intimidation, insult, annoyance, defamation, etc.",
    },
    "bnss": {
        "Chapter IV": "Powers of superior officers of police and aid to the Magistrates and the police",
        "Chapter VIII": "Reciprocal arrangements for assistance in certain matters and procedure for attachment and "
                        "forfeiture of property",
        "Chapter XIV": "Jurisdiction of the criminal Courts in inquiries and trials",
        "Chapter XXVIII": "Provisions as to offences affecting the administration of justice",
        "Chapter XXXIV": "Execution, suspension, remission and commutation of sentences",
    },
    "bsa": {
        "Part I": "Preliminary",
        "Part II": "Relevancy of facts",
        "Part III, Chapter VI": "Of the exclusion of oral evidence by documentary evidence",
    },
    "constitution": {
        "Part VI": "The States",
        "Part VIII": "The Union territories",
        "Part XII, Chapter III": "Property, contracts, rights, liabilities, obligations and suits",
        "Part XIII": "Trade, commerce and intercourse within the territory of India",
        "Part XVII, Chapter III": "Language of the Supreme Court, High Courts, etc.",
        "Part XXI": "Temporary, transitional and special provisions",
        "Part XXII": "Short title, commencement, authoritative text in Hindi and repeals",
    },
}
_NAMES = re.compile(r"\b(india|union|states?|president|hindi|governor|supreme court|high courts?|constitution)\b")


def _group(prefix: str | None, act: str) -> str:
    """'Act › Part V (The Union) › Chapter I (The Executive) › Article 52…' → 'Part V: The Union, Chapter I: The executive'."""
    number, out = "", []
    for h in re.split(r"[›\n]", prefix or ""):
        m = re.match(r"\s*((?:Part|Chapter) \S+)(?: \((.+)\))?\s*$", h)
        if not m:
            continue
        number = f"{number}, {m.group(1)}" if number else m.group(1)
        title = m.group(2) or ""
        title = _FULL[act].get(number) or title[:1].upper() + _NAMES.sub(lambda w: w.group(0).title(), title.lower())[1:]
        out.append(f"{m.group(1)}: {title}" if title else m.group(1))
    return ", ".join(out)


_TABLE_NOTE = ("The Schedule is a table. Its punishment column is not shown, because the Schedule says that column does not set "
               "the punishment. Read the section of the BNS for that.")
_corpus: dict[str, dict] = {}
_read_at = 0.0
REREAD_S = 60


def corpus(missing: bool = False) -> dict[str, dict]:
    """All provisions in reading order: ~1.9k short rows, kept in memory. Read again if a provision is `missing`
    (rows can be added to the index while the server runs), but at most once a minute."""
    global _corpus, _read_at
    if not _corpus or (missing and time.monotonic() - _read_at > REREAD_S):
        _corpus, _read_at = _load(), time.monotonic()
    return _corpus


def _load(version: str | None = None) -> dict[str, dict]:
    from lexrag.retrieval.pipeline import PipelineConfig, load_config_dict

    version = version or PipelineConfig(**load_config_dict("production")).chunking.index_version
    with get_engine().connect() as conn:
        rows = conn.execute(text("""
            WITH law AS (SELECT c.*, d.title, d.source_url FROM chunks c JOIN documents d ON d.id = c.document_id
                         WHERE c.index_version = :v AND d.session_id IS NULL),
                 first_child AS (SELECT DISTINCT ON (parent_id) parent_id, context_prefix FROM law
                                 WHERE parent_id IS NOT NULL ORDER BY parent_id, ordinal)
            SELECT p.act, p.refs[1] AS ref, p.content, p.page, p.title, p.source_url, f.context_prefix AS prefix
            FROM law p LEFT JOIN first_child f ON f.parent_id = p.id
            WHERE p.is_parent AND p.act = ANY(:acts) ORDER BY p.act, p.ordinal"""), {"v": version, "acts": list(ACTS)}).mappings().all()
    acts: dict[str, dict] = {}
    for r in rows:
        act = acts.setdefault(r["act"], {"title": r["title"], "source_url": r["source_url"], "items": {}})
        header, _, body = r["content"].partition("\n")
        table = r["ref"].startswith("bnss/schedule-first-")
        item = act["items"].setdefault(r["ref"], {
            "title": _PART.sub("", header), "page": r["page"], "parts": [], "table": table,
            "group": "First Schedule: which offences are bailable" if table else _group(r["prefix"], r["act"])})
        item["parts"].append(body)
    return acts


def _act(act: str) -> dict:
    found = corpus().get(act)
    if not found:
        raise HTTPException(404, "no such act")
    return found


def _entry(ref: str, item: dict) -> dict:
    title = item["title"]
    if m := re.match(r"(?:Article|Section) \S+\. (.+)", title):
        title = m.group(1)
    return {"slug": ref.partition("/")[2], "label": label_for_ref(ref).rpartition(",")[0], "title": title}


def _links(linked: list, out: bool) -> list[dict]:
    """Provisions this one refers to (or that refer to it), in reading order."""
    data, found = corpus(), []
    for act in ACTS:
        refs = {n.ref for n in linked if n.out == out}
        found += [{"act": act, **_entry(r, it)} for r, it in data.get(act, {"items": {}})["items"].items() if r in refs]
    return found


@router.get("")
def list_acts():
    data = corpus()
    return {"acts": [{"act": a, "title": data[a]["title"], "provisions": sum(not it["table"] for it in data[a]["items"].values()),
                      "source_url": data[a]["source_url"]} for a in ACTS if a in data]}


@router.get("/{act}")
def contents(act: str):
    a = _act(act)
    return {"act": act, "title": a["title"], "source_url": a["source_url"],
            "items": [{**_entry(ref, it), "group": it["group"]} for ref, it in a["items"].items()]}


@router.get("/{act}/{slug}")
def provision(act: str, slug: str):
    a, ref = _act(act), f"{act}/{slug}"
    if ref not in a["items"]:
        a = corpus(missing=True)[act]
    refs = list(a["items"])
    if ref not in a["items"]:
        raise HTTPException(404, "no such provision")
    i, it = refs.index(ref), a["items"][ref]

    def neighbour(j: int) -> dict | None:
        return _entry(refs[j], a["items"][refs[j]]) if 0 <= j < len(refs) else None
    linked = neighbours([ref])
    return {"act": act, "act_title": a["title"], "ref": ref, "refers_to": _links(linked, True), "referred_by": _links(linked, False), **_entry(ref, it), "group": it["group"],
            "note": _TABLE_NOTE if re.search(r"-first-\d", ref) else None,
            "page": it["page"], "source_url": a["source_url"], "body": join_parts(it["parts"]),
            "prev": neighbour(i - 1), "next": neighbour(i + 1)}
