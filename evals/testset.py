"""Test set: schema, JSONL files, validation, dev/test split, loading into Postgres.

Files (evals/testset/):
  golden.jsonl            written by a human — the most trusted items
  seed.jsonl              hand-picked starter questions (refs verified against the corpus)
  synthetic.jsonl         LLM-generated from the corpus; `source` becomes 'synthetic_reviewed' once a human
                          accepts it in review_cli.py
  refs_catalog.csv        every valid citation key (ref,label,title) — use it when writing golden items

    uv run python -m evals.testset catalog     # (re)build refs_catalog.csv from the corpus
    uv run python -m evals.testset load        # validate all files, assign splits, upsert into Postgres
    uv run python -m evals.testset stats
"""
from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

TESTSET_DIR = Path(__file__).parent / "testset"
CATALOG = TESTSET_DIR / "refs_catalog.csv"
FILES = ["golden.jsonl", "seed.jsonl", "synthetic.jsonl"]
# Held out: its own test set version, every item in the test split, scored once per pipeline (evals/run.py --final).
# Kept out of FILES on purpose: the dev split is drawn from FILES, and new items there would reshuffle it.
HELDOUT, HELDOUT_VERSION = "heldout.jsonl", "holdout1"
HELDOUT_LOCK = TESTSET_DIR / "heldout.lock"
QTYPES = ("factual", "multi_hop", "comparison", "unanswerable", "conversational", "figure")
TRUST = {"human": 0, "seed": 1, "synthetic_reviewed": 2, "synthetic": 3, "production": 1}


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class TestItem(BaseModel):
    qid: str
    qtype: Literal["factual", "multi_hop", "comparison", "unanswerable", "conversational", "figure"]
    question: str
    chat_history: list[Turn] = Field(default_factory=list)
    standalone_question: str | None = None      # conversational: the question rewritten without history
    reference_answer: str | None = None
    relevant_refs: list[str] = Field(default_factory=list)
    source: Literal["human", "seed", "synthetic", "synthetic_reviewed", "production"] = "human"
    split: Literal["dev", "test"] = "test"
    notes: str | None = None

    @field_validator("question")
    @classmethod
    def _q(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("empty question")
        return v.strip()

    @model_validator(mode="after")
    def _consistent(self):
        if self.qtype == "unanswerable" and self.relevant_refs:
            raise ValueError(f"{self.qid}: unanswerable items must have no relevant_refs")
        if self.qtype != "unanswerable" and not self.relevant_refs:
            raise ValueError(f"{self.qid}: answerable items need relevant_refs")
        if self.qtype == "conversational" and not self.chat_history:
            raise ValueError(f"{self.qid}: conversational items need chat_history")
        return self

    @property
    def retrieval_question(self) -> str:
        return self.standalone_question or self.question


# --- files ----------------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if line and not line.startswith("//"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path.name}:{n}: invalid JSON ({e})") from e
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def load_catalog() -> set[str]:
    if not CATALOG.exists():
        raise FileNotFoundError("run: uv run python -m evals.testset catalog")
    with CATALOG.open(encoding="utf-8") as f:
        return {row["ref"] for row in csv.DictReader(f)}


# Rows of the BNSS First Schedule (bnss/schedule-first-303) are indexed from the table, not parsed as provisions,
# so they aren't in the catalogue.
_SCHEDULE_ROW = re.compile(r"^bnss/schedule-first-\d+[a-z]*$")


def known_ref(ref: str, catalog: set[str]) -> bool:
    return ref in catalog or bool(_SCHEDULE_ROW.match(ref))


def load_items(include_unreviewed: bool = True, files: list[str] = FILES) -> list[TestItem]:
    """All test items from all files, validated against the refs catalogue."""
    catalog = load_catalog()
    items: list[TestItem] = []
    seen: set[str] = set()
    for name in files:
        for row in read_jsonl(TESTSET_DIR / name):
            if row.get("status") == "rejected":
                continue
            row = {k: v for k, v in row.items() if k in TestItem.model_fields}
            item = TestItem(**row)
            if item.source == "synthetic" and not include_unreviewed:
                continue
            unknown = [r for r in item.relevant_refs if not known_ref(r, catalog)]
            if unknown:
                raise ValueError(f"{name} {item.qid}: unknown refs {unknown} (see refs_catalog.csv)")
            if item.qid in seen:
                raise ValueError(f"duplicate qid {item.qid}")
            seen.add(item.qid)
            items.append(item)
    return items


def assign_splits(items: list[TestItem], dev_size: int = 30, seed: int = 7) -> list[TestItem]:
    """Stratified dev subset (by qtype), preferring the most trusted sources. Deterministic."""
    rng = random.Random(seed)
    by_type: dict[str, list[TestItem]] = {}
    for it in sorted(items, key=lambda i: i.qid):
        it.split = "test"
        by_type.setdefault(it.qtype, []).append(it)
    total = len(items)
    quotas = {t: max(1, round(dev_size * len(v) / total)) for t, v in by_type.items()} if total else {}
    for t, group in by_type.items():
        rng.shuffle(group)
        group.sort(key=lambda i: TRUST[i.source])       # stable: trusted first, random within a tier
        for it in group[: quotas[t]]:
            it.split = "dev"
    return items


# --- database --------------------------------------------------------------------------------------------
def upsert_db(items: list[TestItem], version: str) -> int:
    from sqlalchemy import text

    from lexrag.db.session import get_engine

    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM testset WHERE version = :v AND NOT (qid = ANY(:q))"),
                     {"v": version, "q": [i.qid for i in items]})
        conn.execute(text("""
            INSERT INTO testset (version, qid, qtype, question, chat_history, standalone_question,
                                 reference_answer, relevant_refs, source, split, notes)
            VALUES (:version, :qid, :qtype, :question, CAST(:chat_history AS jsonb), :standalone_question,
                    :reference_answer, :relevant_refs, :source, :split, :notes)
            ON CONFLICT (version, qid) DO UPDATE SET
                qtype = EXCLUDED.qtype, question = EXCLUDED.question, chat_history = EXCLUDED.chat_history,
                standalone_question = EXCLUDED.standalone_question, reference_answer = EXCLUDED.reference_answer,
                relevant_refs = EXCLUDED.relevant_refs, source = EXCLUDED.source, split = EXCLUDED.split,
                notes = EXCLUDED.notes"""),
            [{**i.model_dump(exclude={"chat_history"}), "version": version,
              "chat_history": json.dumps([t.model_dump() for t in i.chat_history])} for i in items])
    return len(items)


def fetch_db(version: str, split: str | None = None) -> list[tuple[int, TestItem]]:
    from sqlalchemy import text

    from lexrag.db.session import get_engine

    sql = "SELECT * FROM testset WHERE version = :v" + (" AND split = :s" if split else "") + " ORDER BY qid"
    with get_engine().connect() as conn:
        rows = conn.execute(text(sql), {"v": version, "s": split}).mappings().all()
    return [(r["id"], TestItem(**{k: r[k] for k in TestItem.model_fields if k in r and r[k] is not None}))
            for r in rows]


# --- held-out set -------------------------------------------------------------------------------------------
def heldout_hash() -> str:
    import hashlib

    return hashlib.sha256((TESTSET_DIR / HELDOUT).read_bytes()).hexdigest()


def check_heldout_lock() -> None:
    """The questions may not change once locked: editing them after seeing results would make them tuned, not held out."""
    if not HELDOUT_LOCK.exists():
        raise SystemExit(f"{HELDOUT} is not locked yet: uv run python -m evals.testset lock")
    if HELDOUT_LOCK.read_text(encoding="utf-8").strip() != heldout_hash():
        raise SystemExit(f"{HELDOUT} changed after it was locked. Held-out questions must not be edited; "
                         "write a new held-out file instead.")


# --- catalogue -------------------------------------------------------------------------------------------
def build_catalog() -> int:
    from lexrag.generation.citation_check import label_for_ref
    from lexrag.ingestion.corpus import CORPUS_DIR
    from lexrag.ingestion.structure import ACTS, parse_statute

    rows = []
    for act in ACTS:
        for p in parse_statute(CORPUS_DIR / f"{act}.pdf", act):
            rows.append({"ref": p.ref, "label": label_for_ref(p.ref), "title": p.title,
                         "omitted": "Omitted" in p.text[:120]})
    with CATALOG.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ref", "label", "title", "omitted"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "stats"
    version = sys.argv[2] if len(sys.argv) > 2 else "v1"
    if cmd == "catalog":
        print(f"{build_catalog()} refs → {CATALOG}")
    elif cmd == "lock":
        HELDOUT_LOCK.write_text(heldout_hash() + "\n", encoding="utf-8")
        print(f"locked {HELDOUT} → {HELDOUT_LOCK}")
    elif cmd == "load-heldout":
        check_heldout_lock()
        items = load_items(files=[HELDOUT])
        for it in items:
            it.split = "test"
        print(f"upserted {upsert_db(items, HELDOUT_VERSION)} into testset version {HELDOUT_VERSION}:",
              dict(Counter(i.qtype for i in items)))
    elif cmd in ("load", "stats"):
        items = assign_splits(load_items())
        print(f"{len(items)} items")
        print(" by source:", dict(Counter(i.source for i in items)))
        print(" by type:  ", dict(Counter(i.qtype for i in items)))
        print(" dev split:", dict(Counter(i.qtype for i in items if i.split == "dev")))
        if cmd == "load":
            print(f"upserted {upsert_db(items, version)} into testset version {version}")
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
