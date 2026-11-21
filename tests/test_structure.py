"""Statute parser regression tests. Need the corpus: `uv run python scripts/download_corpus.py`."""
from functools import cache
from pathlib import Path

import pytest

from lexrag.ingestion.parsers import clean_amendment_markers, clean_page
from lexrag.ingestion.structure import parse_statute

CORPUS = Path("data/corpus")
needs_corpus = pytest.mark.skipif(not (CORPUS / "bns.pdf").exists(), reason="corpus not downloaded")


@cache
def provisions(act: str) -> dict[str, object]:
    return {p.ref: p for p in parse_statute(CORPUS / f"{act}.pdf", act)}


# --- pure helpers ------------------------------------------------------------------------------------------
def test_clean_page_drops_furniture():
    raw = "P a g e | 46\nChapters and Sections HomePage\n16\nTHE CONSTITUTION OF INDIA\n(Part III.—Fundamental Rights)\nReal text"
    assert clean_page(raw) == "Real text"


def test_clean_amendment_markers():
    assert clean_amendment_markers("1[(2) The States]") == "(2) The States]"
    assert clean_amendment_markers("3*[239A. Creation") == "239A. Creation"
    assert clean_amendment_markers("article 21(1)[sic]") == "article 21(1)[sic]"


# --- whole-corpus counts -----------------------------------------------------------------------------------
@needs_corpus
@pytest.mark.parametrize("act,unit,expected", [("bns", "section", 358), ("bnss", "section", 531),
                                               ("bsa", "section", 170)])
def test_section_counts(act, unit, expected):
    numbers = [int(p.number) for p in provisions(act).values() if p.kind == unit]
    assert numbers == list(range(1, expected + 1))


@needs_corpus
def test_constitution_counts():
    ps = provisions("constitution").values()
    articles = [p for p in ps if p.kind == "article"]
    omitted = [p for p in articles if "Omitted" in p.text[:120]]
    assert len(articles) - len(omitted) == 470          # official count of operative articles
    assert sum(p.kind == "schedule" for p in ps) == 12
    assert all(p.title for p in articles)


# --- known provisions --------------------------------------------------------------------------------------
@needs_corpus
@pytest.mark.parametrize("act,ref,title,starts,path", [
    ("constitution", "constitution/article-21", "Protection of life and personal liberty",
     "No person shall be deprived", "constitution/part-III/article-21"),
    ("constitution", "constitution/article-370", "Temporary provisions with respect to the State of Jammu and Kashmir",
     "(1) Notwithstanding", "constitution/part-XXI/article-370"),
    ("constitution", "constitution/article-239a", None, None, None),
    ("bns", "bns/section-103", "Punishment for murder", "(1) Whoever commits murder", "bns/chapter-VI/section-103"),
    ("bnss", "bnss/section-198", None, "(a) When it is uncertain", None),
    ("bsa", "bsa/section-63", "Admissibility of electronic records", "Notwithstanding",
     "bsa/part-III/chapter-V/section-63"),
])
def test_known_provisions(act, ref, title, starts, path):
    p = provisions(act)[ref]
    if title:
        assert p.title == title
    if starts:
        assert p.text.startswith(starts)
    if path:
        assert p.structure_path == path


@needs_corpus
def test_marginal_headings_not_leaked():
    """The next section's side heading must not remain at the end of the previous section."""
    bns = provisions("bns")
    assert not bns["bns/section-102"].text.rstrip().endswith("Punishment for murder")
    assert "Fundamental duties" not in provisions("constitution")["constitution/article-51"].text
