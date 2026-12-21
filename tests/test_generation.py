"""Generation + citation verification tests, with a fake LLM (no API calls)."""
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from lexrag.generation.answer import fit_budget, generate_grounded, generate_legacy
from lexrag.generation.citation_check import (
    insert_missing_markers,
    label_for_ref,
    normalise,
    quote_found,
    verify,
)
from lexrag.model.models import NOT_COVERED, Citation, LLMAnswer, LLMCitation
from lexrag.retrieval.types import RetrievedChunk

S103 = ("Section 103. Punishment for murder\n(1) Whoever commits murder shall be punished with death or "
        "imprisonment for life, and shall also be liable to fine.")
MULTI = ("Section 104. Punishment for murder by life-convict\nWhoever, being under sentence of imprisonment "
         "for life, commits murder, shall be punished with death.\n\nSection 105. Punishment for culpable "
         "homicide not amounting to murder\nWhoever commits culpable homicide not amounting to murder shall be "
         "punished with imprisonment for life.")


def chunk(i, content, refs):
    return RetrievedChunk(id=i, content=content, refs=refs, structure_path=None, act="bns", page=1)


SOURCES = [chunk(10, S103, ["bns/section-103"]), chunk(11, MULTI, ["bns/section-104", "bns/section-105"])]


# --- citation_check ----------------------------------------------------------------------------------------
def test_normalise_unifies_quotes_dashes_space():
    assert normalise("  “Child”  means —\n any ") == 'child" means - any'


def test_quote_must_match_word_for_word():
    real = "shall be punished with death or imprisonment for life"
    assert quote_found(real, S103)
    assert quote_found("Shall be punished with death, or  imprisonment for the life", S103)        # case, commas, articles
    assert quote_found("Whoever commits murder ... liable to fine", S103)                         # shown omission
    # each of these is over 90% similar to the act, and each changes the law
    long = "whoever commits theft shall be punished with imprisonment for a term which may extend to three years or with fine"
    for wrong in (long.replace("three", "seven"), long.replace("may", "shall not"), long.replace(" or with", " and with"),
                  long.replace(" which may extend to", "")):
        assert not quote_found(wrong, f"(2) {long}, or with both")
    assert not quote_found("liable to fine ... commits murder", S103)                             # wrong order
    assert not quote_found("murder ... not ... punished", S103)                                   # stitched from single words


def test_label_for_ref():
    assert label_for_ref("bns/section-103") == "Section 103, BNS"
    assert label_for_ref("constitution/article-21a") == "Article 21A, Constitution"
    assert label_for_ref("constitution/schedule-seventh") == "Seventh Schedule, Constitution"
    assert label_for_ref("constitution/preamble") == "Preamble, Constitution"
    assert label_for_ref(None) == "Uploaded document"


def test_verify_keeps_good_drops_bad_and_strips_markers():
    raw = LLMAnswer(answerable=True, confidence="high",
                    answer="Murder: death or life imprisonment [1]. Also a fine of ten lakh [2]. Bogus [7].",
                    citations=[LLMCitation(source=1, quote="punished with death or imprisonment for life"),
                               LLMCitation(source=2, quote="a fine of ten lakh rupees is payable"),
                               LLMCitation(source=7, quote="does not exist anywhere at all")])
    v = verify(raw, SOURCES)
    assert [c.marker for c in v.citations] == [1]
    assert v.citations[0].reference == "Section 103, BNS"
    assert v.dropped == 2
    assert "[1]" in v.answer and "[2]" not in v.answer and "[7]" not in v.answer
    assert v.unsupported_markers == [2, 7]


def test_verify_attributes_quote_to_right_provision_in_multi_section_chunk():
    raw = LLMAnswer(answerable=True, confidence="high", answer="Culpable homicide: life [2].",
                    citations=[LLMCitation(source=2, quote="culpable homicide not amounting to murder shall be punished")])
    [c] = verify(raw, SOURCES).citations
    assert c.ref == "bns/section-105" and c.reference == "Section 105, BNS"


def test_verify_rejects_too_short_quotes():
    raw = LLMAnswer(answerable=True, confidence="high", answer="Yes [1].",
                    citations=[LLMCitation(source=1, quote="murder")])
    assert verify(raw, SOURCES).citations == []


def test_insert_missing_markers_aligns_to_best_sentence():
    cits = [Citation(marker=1, chunk_id=10, act="bns", reference="Section 103, BNS", ref="bns/section-103",
                     quote="punished with death or imprisonment for life")]
    text, n = insert_missing_markers("Murder is serious. It is punished with death or imprisonment for life.", cits)
    assert n == 1 and text == "Murder is serious. It is punished with death or imprisonment for life [1]."
    assert insert_missing_markers("Already marked [1].", cits) == ("Already marked [1].", 0)


def test_fit_budget_keeps_rank_order():
    cs = [chunk(i, "x" * 500, [f"bns/section-{i}"]) for i in range(5)]
    assert [c.id for c in fit_budget(cs, 1200)] == [0, 1]
    assert len(fit_budget([chunk(9, "y" * 5000, ["bns/section-9"])], 1000)[0].content) == 1000


# --- generation with a fake LLM ----------------------------------------------------------------------------
class FakeLLM:
    """Mimics ChatGroq.with_structured_output(include_raw=True) and plain invoke."""

    def __init__(self, answers, text="I don't know."):
        self.answers, self.calls, self.text = list(answers), 0, text

    def with_structured_output(self, schema, method="json_schema", include_raw=False):
        def run(_):
            self.calls += 1
            item = self.answers.pop(0)
            if isinstance(item, Exception):
                raise item
            return {"parsed": item, "raw": AIMessage(content="", usage_metadata={
                "input_tokens": 100, "output_tokens": 20, "total_tokens": 120}), "parsing_error": None}
        return RunnableLambda(run)

    def invoke(self, _):
        return AIMessage(content=self.text)


def good():
    return LLMAnswer(answerable=True, confidence="high", answer="Death or life imprisonment [1].",
                     citations=[LLMCitation(source=1, quote="punished with death or imprisonment for life")])


def bad_quote():
    return LLMAnswer(answerable=True, confidence="high", answer="Ten years [1].",
                     citations=[LLMCitation(source=1, quote="imprisonment for ten years and a fine")])


def test_grounded_happy_path():
    llm = FakeLLM([good()])
    ans, stats = generate_grounded(llm, "punishment for murder?", SOURCES)
    assert ans.answerable and ans.grounded and ans.attempts == 1 and len(ans.citations) == 1
    assert stats.llm_calls == 1 and stats.input_tokens == 100


def test_grounded_regenerates_once_when_no_citation_verifies():
    llm = FakeLLM([bad_quote(), good()])
    ans, stats = generate_grounded(llm, "punishment for murder?", SOURCES)
    assert ans.grounded and ans.attempts == 2 and stats.llm_calls == 2


def test_grounded_gives_up_after_two_bad_attempts():
    ans, _ = generate_grounded(FakeLLM([bad_quote(), bad_quote()]), "q", SOURCES)
    assert ans.answerable and not ans.grounded and ans.citations == [] and ans.confidence == "low"


def test_refusal_and_empty_context():
    refuse = LLMAnswer(answerable=False, answer="anything", citations=[], confidence="high")
    ans, _ = generate_grounded(FakeLLM([refuse]), "GST rate on cars?", SOURCES)
    assert not ans.answerable and ans.answer == NOT_COVERED
    ans, stats = generate_grounded(FakeLLM([]), "q", [])
    assert not ans.answerable and stats.llm_calls == 0


def test_provider_error_falls_back_to_other_method():
    llm = FakeLLM([RuntimeError("json_validate_failed"), good()])
    ans, stats = generate_grounded(llm, "q", SOURCES)
    assert ans.grounded and stats.llm_calls == 2 and stats.errors


def test_rate_limit_raises_instead_of_refusing():
    class RateLimitError(Exception):
        pass

    llm = FakeLLM([RateLimitError("Error code: 429 - tokens per day"), good()])
    try:
        generate_grounded(llm, "q", SOURCES)
    except RateLimitError:
        assert llm.calls == 1      # no method-switch retry, no "not covered" answer
    else:
        raise AssertionError("a rate limit must surface, not become a refusal")


def test_legacy_maps_i_dont_know_to_refusal():
    llm = RunnableLambda(lambda _: AIMessage(content="I don't know."))
    ans, _ = generate_legacy(llm, "q", SOURCES)
    assert not ans.answerable and ans.answer == NOT_COVERED and not ans.grounded
    llm = RunnableLambda(lambda _: AIMessage(content="Death or life imprisonment."))
    ans, _ = generate_legacy(llm, "q", SOURCES)
    assert ans.answerable and ans.citations == []


# --- sentences without a citation ---------------------------------------------------------------------------
CONFESSION = chunk(20, "Section 23. Confession to police officer\n(1) No confession made to a police officer shall be "
                       "proved as against a person accused of any offence.", ["bsa/section-23"])
THEFT = chunk(21, "Section 303. Theft\n(1) Illustration. A cuts a tree.\n(2) Whoever commits theft shall be punished with "
                  "imprisonment of either description for a term which may extend to three years, or with fine, or with "
                  "both.", ["bns/section-303"])


def _cover(answer, sources=(CONFESSION, THEFT), citations=()):
    from lexrag.generation.coverage import cover

    return cover(answer, list(citations), list(sources))


def test_uncited_sentence_gets_the_clause_it_restates():
    text, [c], uncited = _cover("Theft is punished with imprisonment for a term of up to 3 years, or with fine, or with both.")
    assert text.endswith("or with both [2].") and uncited == []
    assert c.reference == "Section 303, BNS" and c.quote.startswith("Whoever commits theft") and quote_found(c.quote, THEFT.content)


def test_changed_number_or_dropped_not_is_never_cited():
    for wrong in ("Theft is punished with imprisonment for a term which may extend to seven years, or with fine, or with both.",
                  "A confession made to a police officer shall be proved against a person accused of an offence."):
        assert _cover(wrong) == (wrong, [], [wrong])
    assert _cover("No confession made to a police officer can be proved against a person accused of any offence.")[2] == []


def test_schedule_headings_do_not_make_an_offence_bailable():
    murder = chunk(22, "First Schedule entry for BNS section 103\nSection 103(1), BNS: Murder. Cognizable or non-cognizable: "
                       "Cognizable. Bailable or non-bailable: Non-bailable. Triable by: Court of Session.",
                   ["bnss/schedule-first-103"])
    wrong, right = (f"Murder is a cognizable, {x} offence triable by the Court of Session." for x in ("bailable", "non-bailable"))
    assert _cover(wrong, [murder]) == (wrong, [], [wrong])
    assert _cover(right, [murder])[2] == []


def test_lead_ins_and_refusals_are_not_flagged():
    for fine in ("Yes.", "The rules are:", "The sources do not say whether bail is a right in this situation.", "1. "):
        assert _cover(fine)[2] == []
    cited = "Theft is punished with up to three years [2]. The judge will usually be lenient with young people."
    assert _cover(cited)[2] == ["The judge will usually be lenient with young people."]


def test_abbreviations_do_not_end_a_sentence():
    from lexrag.generation.citation_check import SENTENCE

    text = "Only if cognizable, i.e., under s. 303, or e.g. Section 2.5 etc. apply [1]. Next one."
    assert [m.group().strip() for m in SENTENCE.finditer(text)] == [text[:-10], "Next one."]


def test_uncited_sentences_reach_the_answer():
    raw = LLMAnswer(answerable=True, confidence="high",
                    answer="Murder: death or life imprisonment [1]. Judges usually prefer the lighter sentence in practice.",
                    citations=[LLMCitation(source=1, quote="punished with death or imprisonment for life")])
    ans, _ = generate_grounded(FakeLLM([raw]), "q", SOURCES)
    assert ans.uncited == ["Judges usually prefer the lighter sentence in practice."] and len(ans.citations) == 1


def test_a_long_sentence_copied_from_the_act_is_covered():
    law = ("Whoever holds any office of profit under the Government of India or the Government of any State specified in the "
           "First Schedule, other than an office declared by the Legislature of the State by law to be one that does not "
           "disqualify its holder, or has voluntarily acquired the citizenship of a foreign country, shall be disqualified for "
           "being chosen as a member of the Legislative Assembly")
    [c] = _cover(law + ".", [chunk(23, f"Article 191. Disqualifications\n{law}.", ["constitution/article-191"])])[1]
    assert quote_found(c.quote, law)
