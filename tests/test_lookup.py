"""Sections named by number, and the BNSS First Schedule. The parsing tests need no network and no database."""
import pytest

from lexrag.labels import schedule_label
from lexrag.retrieval import lookup
from lexrag.retrieval.lookup import named_refs, needs_schedule, schedule_ref
from lexrag.retrieval.types import RetrievedChunk
from tests.test_retrieval import needs_index
from tests.test_structure import needs_corpus, provisions


@pytest.mark.parametrize(("question", "refs"), [
    ("What does section 303 of the BNS say?", ["bns/section-303"]),
    ("Is section 303(2) of BNS bailable?", ["bns/section-303"]),
    ("BNS 303", ["bns/section-303"]),
    ("sections 303 and 304 of the Bharatiya Nyaya Sanhita", ["bns/section-303", "bns/section-304"]),
    ("under section 103 of the bns, 2023", ["bns/section-103"]),
    ("difference between BNS section 101 and section 103", ["bns/section-101", "bns/section-103"]),
    ("articles 14, 19 and 21", ["constitution/article-14", "constitution/article-19", "constitution/article-21"]),
    ("Article 21A", ["constitution/article-21a"]),
    ("section 3 of the Constitution", ["constitution/article-3"]),
    # the same number in a repealed or different law is a different rule
    ("section 302 IPC punishment", []),
    ("punishment under section 302 of the Indian Penal Code", []),
    ("compare section 35 BNSS and section 41 CrPC", ["bnss/section-35"]),
    ("section 66A of the IT Act", []),
    ("section 25 of the Arms Act, 1959", []),
    ("section 138 of the Negotiable Instruments Act", []),
])
def test_sections_named_in_a_question(question, refs):
    assert named_refs(question) == (refs, [])


def test_section_without_its_act_is_only_possible():
    assert named_refs("I am charged under section 318(4)") == ([], ["bns/section-318", "bnss/section-318", "bsa/section-318"])


def test_schedule_is_used_only_when_asked_for():
    assert all(map(needs_schedule, ["Is theft bailable?", "is it a cognisable offence", "arrest without a warrant for cheating",
                                    "Which court tries murder?"]))
    assert not any(map(needs_schedule, ["What is the punishment for theft?", "What is anticipatory bail?"]))
    assert schedule_ref("bns/section-303") == "bnss/schedule-first-303" and schedule_ref("bnss/section-35") is None
    assert schedule_label("first-303") == "First Schedule entry for BNS section 303" and schedule_label("fifth") == "Fifth Schedule"


def _chunk(i, ref):
    return RetrievedChunk(id=i, content=ref, refs=[ref], structure_path=None, act=ref.split("/")[0], page=1)


def test_named_sections_are_added_without_displacing_the_best_result(monkeypatch):
    found = [_chunk(i, f"bnss/section-{i}") for i in range(1, 7)]
    monkeypatch.setattr(lookup, "fetch", lambda refs, v: {r: [_chunk(100 + n, r)] for n, r in enumerate(refs)})
    out = lookup.place("Is section 303 of the BNS bailable?", found, "v", 6)
    # second, not first; six sections as before; the schedule entry comes on top
    assert [c.refs[0] for c in out[:3]] == ["bnss/section-1", "bns/section-303", "bnss/section-2"]
    assert len(out) == 7 and out[-1].refs == ["bnss/schedule-first-303"]
    # no act named, but search already found one of the three: that one is meant
    assert [c.refs[0] for c in lookup.place("explain section 3", found, "v", 6)[:2]] == ["bnss/section-1", "bnss/section-3"]
    assert lookup.place("what is murder", found * 2, "v", 6) == found


def test_schedule_entries_always_fit_the_prompt():
    from lexrag.generation.answer import fit_budget

    big = [_chunk(i, f"bns/section-{i}") for i in range(1, 4)]
    for c in big:
        c.content = "x" * 400
    row = _chunk(9, "bnss/schedule-first-303")
    assert [c.id for c in fit_budget([*big, row], 1000)] == [1, 2, 9]


@needs_corpus
def test_first_schedule_table():
    ps = provisions("bnss")
    rows = {r: p for r, p in ps.items() if p.table}
    assert len(rows) == 290 and all(p.kind == "schedule" for p in rows.values())
    theft = rows["bnss/schedule-first-303"].text.split("\n")
    assert "Theft. Cognizable or non-cognizable: Cognizable. Bailable or non-bailable: Non-bailable." in theft[0]
    assert "less than 5,000 rupees" in theft[1] and "Bailable or non-bailable: Bailable." in theft[1]
    # an entry that runs over a page, and one inside cells split by a stray line
    assert "or category as may be notified by the State Government in this behalf. Bailable" in rows["bnss/schedule-first-85"].text
    assert "(b) in case of negligent omission" in rows["bnss/schedule-first-264"].text
    assert not any("Punishment:" in p.text for p in rows.values())         # see first_schedule.py
    bns = provisions("bns")
    assert all(f"bns/section-{r.rsplit('-', 1)[1]}" in bns for r in rows if r[-1].isdigit())


@needs_index
def test_table_stays_out_of_ordinary_searches():
    from lexrag.retrieval.sparse import sparse_search
    from lexrag.retrieval.types import Filters

    v = "parent_child+ctx_struct@v2"
    is_table = [c.refs[0].startswith("bnss/schedule-first-") for c in sparse_search("theft bailable", v, 30)]
    assert is_table and not any(is_table)
    assert all(c.refs[0].startswith("bnss/schedule-first-") for c in sparse_search("theft bailable", v, 5, Filters(tables=True)))
