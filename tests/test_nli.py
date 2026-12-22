"""NLI check of cited sentences (lexrag/generation/nli.py). The model tests run only when the model is downloaded
(python -m lexrag.generation.nli); the rest replace it with a stub."""
import pytest

from lexrag.generation import nli

S303 = ("Section 303. Theft\n(2) Whoever commits theft shall be punished with imprisonment of either description for a "
        "term which may extend to three years, or with fine, or with both and in case of second or subsequent conviction "
        "of any person under this section, he shall be punished with rigorous imprisonment for a term which shall not be "
        "less than one year but which may extend to five years and with fine.")
ROW = ("Section 303(2), BNS: Theft. Cognizable or non-cognizable: Cognizable. Bailable or non-bailable: Non-bailable.\n"
       "Section 303(2), BNS: Where value of property is less than 5,000 rupees. Bailable or non-bailable: Bailable.")


class Asked(list):
    score = 0.9


@pytest.fixture
def stub(monkeypatch):
    """Every pair gets the same score (stub.score); records what the model was asked."""
    asked = Asked()

    def fake(premise, hypothesis):
        asked.append((premise, hypothesis))
        return asked.score
    monkeypatch.setattr(nli, "entailment", fake)
    return asked


def test_changed_number_is_flagged_without_the_model(stub):
    flags, checked = nli.check("Theft is punishable with imprisonment of up to seven years [1].", [S303])
    assert checked == 1 and [f.reason for f in flags] == ["number"] and flags[0].missing == ("7",)
    assert stub == []                                    # the rule decides; no model run needed


def test_number_words_and_digits_are_the_same_number(stub):
    flags, _ = nli.check("Theft is punishable with imprisonment of up to 3 years [1].", [S303])
    assert flags == [] and len(stub) == 1


def test_scale_words_match_digits(stub):
    flags, _ = nli.check("Theft is bailable if the property is worth less than five thousand rupees [1].", [ROW])
    assert flags == []
    flags, _ = nli.check("Theft is bailable if the property is worth less than fifty thousand rupees [1].", [ROW])
    assert [f.missing for f in flags] == [("50000",)]


def test_bailable_swap_is_flagged(stub):
    flags, _ = nli.check("Theft is bailable [1].", [S303])         # the section says nothing about bail
    assert [f.reason for f in flags] == ["number"]


def test_section_named_in_the_sentence_is_not_a_missing_number(stub):
    flags, _ = nli.check("Under section 303, theft may be punished with imprisonment up to three years [1].", [S303])
    assert flags == []


def test_numbers_that_name_things_are_not_claims(stub):
    text = ("A repeat offender is punished under section 71 of the Bharatiya Nyaya Sanhita, 2023 [1]. "
            "Laws under articles 249 or 250 prevail over the State law [1].")
    assert nli.check(text, ["Theft. A repeat offender is punished. Laws prevail over the State law."])[0] == []


def test_a_sentence_copied_word_for_word_needs_no_model(stub):
    flags, checked = nli.check("Whoever commits theft shall be punished with imprisonment of either description [1].", [S303])
    assert (flags, checked, stub) == ([], 1, [])


def test_low_entailment_is_flagged(stub):
    stub.score = 0.05
    flags, _ = nli.check("A thief must always be sent to prison [1].", [S303])
    assert [(f.reason, f.score) for f in flags] == [("nli", 0.05)]


def test_only_cited_sections_are_the_premise(stub):
    nli.check("Theft is punishable with fine [2].", ["unrelated text about murder", S303])
    assert {p for p, _ in stub} == {S303}


def test_sentences_without_markers_and_non_claims_are_skipped(stub):
    text = ("Yes. The rules are: [1]\nTheft is punishable with fine. The sources do not cover appeals [1]. "
            "Theft is punishable with fine [1].")
    flags, checked = nli.check(text, [S303])
    assert checked == 1 and flags == []


def test_marker_outside_the_sources_is_ignored(stub):
    flags, checked = nli.check("Theft is punishable with fine [7].", [S303])
    assert (flags, checked) == ([], 0)


def test_long_sections_are_read_in_overlapping_windows():
    words = [f"w{i}" for i in range(400)]
    parts = nli.windows(" ".join(words))
    assert all(len(p.split()) <= nli.WINDOW for p in parts)
    assert parts[0].split()[0] == "w0" and parts[-1].split()[-1] == "w399"


def test_metrics_for_the_answer_test(stub):
    stub.score = 0.05
    m = nli.metrics("Theft is punishable with fine [1]. Up to seven years [1].", [S303])
    assert m == {"nli_flagged": 1.0, "nli_any": 1.0, "nli_number": 1.0}
    assert nli.metrics("No markers here.", [S303]) == {}


def test_screen_needs_no_model_and_lists_what_is_left(stub):
    text = ("Theft is punishable with imprisonment of up to seven years [1]. "
            "Whoever commits theft shall be punished with imprisonment of either description [1]. "
            "A fine alone is enough for theft [1].")
    flags, left, checked = nli.screen(text, [S303])
    assert stub == [] and checked == 3                   # the copied sentence counts as checked and needs nothing more
    assert [f.reason for f in flags] == ["number"]
    assert left == [("A fine alone is enough for theft.", [1])]


def test_a_sentence_citing_two_sections_is_checked_in_parts():
    h = "Theft is non-bailable, and it may be punished with imprisonment of up to three years; a fine is also possible."
    assert nli.parts(h, 1) == [h]                         # one section: scored whole
    assert nli.parts(h, 2) == ["Theft is non-bailable", "it may be punished with imprisonment of up to three years",
                               "a fine is also possible."]
    assert nli.parts("Theft is cognizable, and non-bailable [1].", 2) == ["Theft is cognizable, and non-bailable [1]."]


def test_the_weakest_part_decides(stub, monkeypatch):
    monkeypatch.setattr(nli, "entailment", lambda premise, hypothesis: 0.05 if "fine" in hypothesis else 0.9)
    two = "Theft is non-bailable [1], and it may be punished with a fine alone [2]."
    flags, _ = nli.check(two, [ROW, S303])
    assert [f.reason for f in flags] == ["nli"]


def test_live_site_needs_the_setting(monkeypatch):
    monkeypatch.delenv("LEXRAG_NLI", raising=False)
    assert not nli.live()
    monkeypatch.setenv("LEXRAG_NLI", "1")
    assert nli.live()


needs_model = pytest.mark.skipif(not (nli.model_dir() / nli.ONNX).exists(),
                                 reason="NLI model not downloaded (python -m lexrag.generation.nli)")


@needs_model
def test_model_supports_a_faithful_sentence():
    assert nli.support("Theft is punishable with imprisonment of up to three years, or fine, or both.", [S303]) > 0.5


@needs_model
def test_model_rejects_a_reversed_sentence():
    assert nli.support("A second conviction for theft can never lead to imprisonment.", [S303]) < nli.THRESHOLD


@needs_model
def test_model_on_the_schedule_row():
    good = "If the value of the stolen property is less than five thousand rupees, theft is bailable."
    assert nli.check(f"{good} [1]", [ROW])[0] == []


@needs_model
def test_model_supports_a_sentence_that_takes_one_half_from_each_section():
    h = "Theft is non-bailable, and the punishment for theft is imprisonment which may extend to three years."
    assert nli.support(h, [ROW, S303]) < nli.THRESHOLD          # neither section says the whole sentence
    assert nli.judge(h, [ROW, S303]) is None                    # but each half is in one of them
