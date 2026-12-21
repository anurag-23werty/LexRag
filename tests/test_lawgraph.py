"""The law graph: references read from the acts, the LadybugDB file, and adding linked provisions to search results."""
import pytest

from lexrag.ingestion.structure import Provision
from lexrag.lawgraph import expand, store
from lexrag.lawgraph.extract import Link, extract
from lexrag.retrieval.types import RetrievedChunk


def P(act, number, text="", kind=None):
    return Provision(act, kind or ("article" if act == "constitution" else "section"), str(number), "", text, 1, 1)


ALL = [P("bns", n) for n in range(1, 359)] + [P("bnss", n) for n in range(1, 532)] + [P("bsa", n) for n in range(1, 171)] \
    + [P("constitution", n) for n in range(1, 396)] + [P("constitution", "243ZA"), P("constitution", "tenth", kind="schedule")]


def targets(act, number, text):
    p = P(act, number, text)
    links = extract([p if q.ref == p.ref else q for q in ALL])
    return [x.target for x in links]


@pytest.mark.parametrize(("act", "text", "expected"), [
    ("bns", "an offence punishable under section 64 or section 65", ["bns/section-64", "bns/section-65"]),
    ("bns", "sections 183 to 185 (both inclusive)", ["bns/section-183", "bns/section-184", "bns/section-185"]),
    ("bnss", "clause (b) of sub-section (1) of section 215", ["bnss/section-215"]),
    ("bnss", "under section 64, section 65 or sub-section (2) of section 70 of the Bharatiya Nyaya Sanhita, 2023",
     ["bns/section-64", "bns/section-65", "bns/section-70"]),
    ("bnss", "under section 117 of the Bharatiya Nyaya Sanhita, 2023. He may be convicted under section 122 of that Sanhita",
     ["bns/section-117", "bns/section-122"]),
    ("bnss", ("any of the following sections of the Bharatiya Nyaya Sanhita, 2023, namely:— (i) sections 103 to 105 (both "
             "inclusive); (ii) section 307, shall give information under section 35"),
     ["bns/section-103", "bns/section-104", "bns/section-105", "bns/section-307", "bnss/section-35"]),
    ("bnss", "sections 206 to 209 (both inclusive but excluding section 208) of the Bharatiya Nyaya Sanhita, 2023",
     ["bns/section-206", "bns/section-207", "bns/section-209"]),
    ("bnss", "under article 226 of the Constitution", ["constitution/article-226"]),
    ("constitution", "disqualified under the Tenth Schedule or article 243ZA",
     ["constitution/article-243za", "constitution/schedule-tenth"]),
    # other laws, itself, and provisions that do not exist
    ("bns", "section 5 of the Companies Act, 2013", []),
    ("constitution", "section 2 of the Constitution (Forty-second Amendment) Act, 1976", []),
    ("bns", "this section, section 300 and section 999", []),
])
def test_references(act, text, expected):
    assert targets(act, 300, text) == expected


def test_long_ranges_are_marked():
    links = extract([P("bnss", 531, "sections 1 to 20 and section 30"), *[p for p in ALL if p.ref != "bnss/section-531"]])
    assert {x.target: x.broad for x in links}["bnss/section-10"] is True
    assert {x.target: x.broad for x in links}["bnss/section-30"] is False


@pytest.fixture
def graph(tmp_path, monkeypatch):
    monkeypatch.setenv("LEXRAG_GRAPH_DIR", str(tmp_path))
    monkeypatch.setattr(store, "_connection", None)
    monkeypatch.setattr(store, "_failed", False)
    return tmp_path


def test_real_links_both_ways(graph):
    found = {(n.ref, n.out) for n in store.neighbours(["constitution/article-357"])}
    assert ("constitution/article-356", True) in found
    assert ("constitution/article-357", False) in {(n.ref, n.out) for n in store.neighbours(["constitution/article-356"])}
    assert len(list(graph.glob("*.lbug"))) == 1
    assert store.neighbours([]) == [] and store.neighbours(["bns/section-9999"]) == []


def test_every_stored_link_names_two_known_provisions():
    links = store.read_links()
    assert len(links) > 1500 and all(x.source != x.target and x.quote for x in links)
    assert len({(x.source, x.target) for x in links}) == len(links)


def test_a_broken_graph_never_breaks_an_answer(graph, monkeypatch):
    def broken():
        raise RuntimeError("disk")
    monkeypatch.setattr(store, "_open", broken)
    assert store.neighbours(["bns/section-103"]) == []
    results = [chunk(1, "bns/section-103")]
    assert expand.add_linked(results, [0.0], "v") == results


def chunk(i, ref):
    return RetrievedChunk(id=i, content=ref, refs=[ref], structure_path=None, act=ref.split("/")[0], page=1)


def test_linked_go_after_the_best_results_and_nothing_is_lost(monkeypatch):
    links = [Link("a/section-1", "a/section-20", "section 20"), Link("a/section-1", "a/section-2", "section 2"),
             Link("a/section-1", "a/section-6", "section 6"), Link("a/section-1", "a/section-30", "section 30"), Link("a/section-1", "a/section-50", "sections 40 to 60", broad=True)]
    monkeypatch.setattr(expand, "neighbours", lambda refs: [store.Neighbour(x.source, x.target, True, x.quote, x.broad) for x in links])
    asked = []

    def closest(refs, vec, version):
        asked.extend(refs)
        return [chunk(20, "a/section-20"), chunk(30, "a/section-30")]
    monkeypatch.setattr(expand, "_closest", closest)
    ranked = [chunk(i, f"a/section-{i}") for i in range(1, 7)] + [chunk(99, "bnss/schedule-first-303")]
    out = expand.add_linked(ranked, [0.0], "v")
    assert asked == ["a/section-20", "a/section-30"]         # not sections 2 and 6 (already found) nor the long range
    assert [c.id for c in out] == [1, 2, 3, 4, 20, 30, 5, 6, 99]
    assert out[4].linked_from == "a/section-1"
    assert expand.add_linked(ranked, None, "v") == ranked    # keyword-only search has no vector to compare with
