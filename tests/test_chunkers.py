"""Chunker tests on synthetic provisions (no corpus or API needed)."""
import pytest

from lexrag.ingestion.chunkers import STRATEGIES, chunk, render_document
from lexrag.ingestion.contextualize import structural_prefix
from lexrag.ingestion.structure import Provision


def prov(n: int, text: str, title: str = "") -> Provision:
    return Provision("bns", "section", str(n), title or f"Title {n}", text, n, n,
                     chapter="VI", chapter_title="Of Offences Affecting The Human Body")


@pytest.fixture
def provisions():
    long_text = "\n".join(f"({i}) " + "word " * 120 for i in range(1, 9))  # ~5k chars, 8 clauses
    return [prov(1, "Short section one."), prov(2, long_text, "Definitions"), prov(3, "Short section three.")]


def test_render_document_spans_cover_each_provision(provisions):
    text, spans = render_document(provisions)
    assert text.startswith("CHAPTER VI — Of Offences Affecting The Human Body")
    for start, end, p in spans:
        assert text[start:end].startswith(f"Section {p.number}. {p.title}")
        assert text[start:end].endswith(p.text)


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
def test_every_provision_is_covered(provisions, strategy):
    chunks = chunk(provisions, strategy)
    covered = {r for c in chunks for r in c.refs}
    assert covered == {"bns/section-1", "bns/section-2", "bns/section-3"}
    assert len({c.content_hash for c in chunks}) == len(chunks)  # no collisions (v0 dedupe bug)


def test_structure_aware_one_chunk_per_short_provision(provisions):
    chunks = chunk(provisions, "structure_aware", max_chars=2500)
    by_ref = {}
    for c in chunks:
        by_ref.setdefault(c.refs[0], []).append(c)
    assert len(by_ref["bns/section-1"]) == 1
    assert by_ref["bns/section-1"][0].content == "Section 1. Title 1\nShort section one."
    long = by_ref["bns/section-2"]
    assert len(long) > 1
    assert all(c.content.startswith("Section 2. Definitions (part ") for c in long)
    assert all(len(c.content) <= 2500 + 60 for c in long)
    # split at clause boundaries, not mid-clause
    assert all(c.content.split("\n", 1)[1].startswith("(") for c in long)


def test_parent_child_links(provisions):
    chunks = chunk(provisions, "parent_child", child_size=300, child_overlap=50)
    parents = {c.key: c for c in chunks if c.is_parent}
    children = [c for c in chunks if not c.is_parent]
    assert parents and children
    assert all(c.parent_key in parents for c in children)
    assert all(c.refs == parents[c.parent_key].refs for c in children)
    assert all(len(c.content) <= 300 + 40 for c in children)  # child size + header


def test_fixed_chunks_can_span_provisions(provisions):
    chunks = chunk(provisions, "fixed", size=200, overlap=50)
    assert any(len(c.refs) > 1 for c in chunks)


def test_structural_prefix():
    p = prov(103, "(1) Whoever commits murder...", "Punishment for murder")
    assert structural_prefix(p) == ("Bharatiya Nyaya Sanhita, 2023 › Chapter VI (Of Offences Affecting The Human "
                                    "Body) › Section 103 (Punishment for murder).")
