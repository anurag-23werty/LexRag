"""Phase 5: planner, multi-query, interleaving and the LangGraph flow (CRAG retry/refuse, filtering, chitchat).
No API or DB calls: fake LLMs, a fake retriever, and the transform cache switched off."""
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from lexrag.generation.service import RAGService
from lexrag.graph.crag import Grades
from lexrag.model.models import NOT_COVERED, LLMAnswer, LLMCitation
from lexrag.query.engine import QueryEngine, interleave
from lexrag.query.multi_query import Queries, expand_queries
from lexrag.query.planner import QueryPlan, explicit_acts
from lexrag.retrieval.pipeline import PipelineConfig, RetrievalPipeline
from lexrag.retrieval.types import RetrievedChunk


@pytest.fixture(autouse=True)
def _no_cache(monkeypatch):
    monkeypatch.setenv("LEXRAG_QUERY_CACHE", "0")


def chunk(i, text="", ref=None):
    return RetrievedChunk(id=i, content=text or f"chunk {i}", refs=[ref or f"bns/section-{i}"],
                          structure_path=None, act="bns", page=1)


S103 = chunk(103, "Section 103. Punishment for murder\n(1) Whoever commits murder shall be punished with death or "
                  "imprisonment for life, and shall also be liable to fine.", "bns/section-103")


class FakeLLM:
    """Structured calls answered per schema (list = one answer per call); plain calls return `text`."""

    def __init__(self, by_schema=None, text="rewritten query"):
        self.by_schema = {k: list(v) if isinstance(v, list) else v for k, v in (by_schema or {}).items()}
        self.text, self.calls = text, []

    def with_structured_output(self, schema, method="json_schema", include_raw=False):
        def run(_):
            self.calls.append(schema.__name__)
            v = self.by_schema[schema.__name__]
            parsed = v.pop(0) if isinstance(v, list) else v
            return {"parsed": parsed, "raw": AIMessage(content=""), "parsing_error": None}
        return RunnableLambda(run)

    def __call__(self, _):
        self.calls.append("text")
        return AIMessage(content=self.text.pop(0) if isinstance(self.text, list) else self.text)


class FakeRetriever(RetrievalPipeline):
    def __init__(self, results, **cfg):
        super().__init__(PipelineConfig(name="test", **cfg))
        self.results, self.seen = results, []

    def retrieve_multi(self, queries, filters=None, rerank_query=None, hyde_text=None, final_k=None):
        self.seen.append({"queries": list(queries), "filters": filters})
        self.last_timings = {"retrieve": 0.0}
        r = self.results(queries[0]) if callable(self.results) else self.results
        return list(r)


# --- planner / transforms ----------------------------------------------------------------------------------
def test_explicit_acts_maps_old_codes():
    assert explicit_acts("Under the CrPC, when is bail a right?") == ["bnss"]
    assert explicit_acts("IPC section for murder vs the Constitution") == ["constitution", "bns"]
    assert explicit_acts("What is the punishment for murder?") == []


def test_plan_single_sub_question_is_no_decomposition():
    assert QueryPlan(sub_questions=["only one"]).sub_questions == []
    assert len(QueryPlan(sub_questions=["a", "b", "c", "d"]).sub_questions) == 3


def test_expand_queries_drops_near_duplicates():
    llm = FakeLLM({"Queries": Queries(queries=["What is the punishment for murder?", "penalty for murder",
                                                "culpable homicide amounting to murder"])})
    qs = expand_queries(llm, "What is the punishment for murder", n=3)
    assert qs == ["What is the punishment for murder", "penalty for murder", "culpable homicide amounting to murder"]


def test_interleave_round_robin_and_dedupe():
    a, b = [chunk(1), chunk(2), chunk(3)], [chunk(9), chunk(1), chunk(8)]
    assert [c.id for c in interleave([a, b], 4)] == [1, 9, 2, 3]


def test_router_act_filter_only_when_question_names_an_act():
    plan = QueryPlan(route="law", acts=["bns"])
    eng = QueryEngine(FakeRetriever([S103], router={"enabled": True, "act_filter": "hard"}),
                      llm=FakeLLM({"QueryPlan": plan}))
    assert eng.plan("Punishment for murder under the BNS?").filters.acts == ["bns"]
    assert eng.plan("Punishment for murder?").filters is None      # planner guessed; question names no act


def test_soft_act_filter_keeps_unfiltered_results():
    plan = QueryPlan(route="law", acts=["bns"])
    r = FakeRetriever(lambda q: [S103], router={"enabled": True})
    r.results = lambda q: [S103] if len(r.seen) == 1 else [chunk(220, ref="bnss/section-220")]
    eng = QueryEngine(r, llm=FakeLLM({"QueryPlan": plan}))
    out = eng.retrieve(eng.plan("Who can complain about an offence under section 85 of the BNS?"))
    assert [c.id for c in out] == [103, 220] and r.seen[0]["filters"].acts == ["bns"] and r.seen[1]["filters"] is None


def test_long_question_never_routed_to_chitchat():
    eng = QueryEngine(FakeRetriever([S103], router={"enabled": True}),
                      llm=FakeLLM({"QueryPlan": QueryPlan(route="chitchat")}))
    assert eng.plan("How does directing another person to apply the public key in a certificate work?").route == "law"
    assert eng.plan("hello!").route == "chitchat"


def test_strict_engine_raises_instead_of_degrading():
    from lexrag.query.engine import TransformError

    class Broken(FakeLLM):
        def with_structured_output(self, schema, method="json_schema", include_raw=False):
            return RunnableLambda(lambda _: (_ for _ in ()).throw(RuntimeError("429 tokens per day")))

    r = FakeRetriever([S103], query={"decompose": True})
    assert QueryEngine(r, llm=Broken()).plan("q").sub_questions == []          # serving: degrade
    with pytest.raises(TransformError):
        QueryEngine(r, llm=Broken(), strict=True).plan("q")                     # evals: fail loudly

    class Garbled(FakeLLM):
        def with_structured_output(self, schema, method="json_schema", include_raw=False):
            return RunnableLambda(lambda _: {"parsed": None, "raw": AIMessage(content="{"),
                                             "parsing_error": "Failed to parse QueryPlan"})

    assert QueryEngine(r, llm=Garbled(), strict=True).plan("q").sub_questions == []  # model failure: measured


def test_decomposition_retrieves_each_sub_question():
    plan = QueryPlan(sub_questions=["arrest without warrant", "punishment for murder"])
    r = FakeRetriever(lambda q: [chunk(1)] if "warrant" in q else [S103], query={"decompose": True})
    eng = QueryEngine(r, llm=FakeLLM({"QueryPlan": plan}))
    out = eng.retrieve(eng.plan("When can police arrest someone for murder and what is the punishment?"))
    assert len(r.seen) == 3 and {c.id for c in out} == {1, 103}


# --- graph -------------------------------------------------------------------------------------------------
def good_answer():
    return LLMAnswer(answerable=True, confidence="high", answer="Death or life imprisonment [1].",
                     citations=[LLMCitation(source=1, quote="punished with death or imprisonment for life")])


def test_without_crag_graph_is_plain_rag():
    gen = FakeLLM({"LLMAnswer": [good_answer()]})
    svc = RAGService(FakeRetriever([S103]), llm=gen, query_llm=FakeLLM())
    r = svc.answer("punishment for murder?")
    assert r.answer.answerable and r.answer.grounded and [c.id for c in r.chunks] == [103]
    assert r.query_stats.calls == 0


def test_crag_filters_irrelevant_passages():
    gen = FakeLLM({"LLMAnswer": [good_answer()]})
    q = FakeLLM({"Grades": [Grades(relevant_ids=[2])]})
    svc = RAGService(FakeRetriever([chunk(5, "Section 5. Commutation of sentence"), S103], crag={"enabled": True}),
                     llm=gen, query_llm=q)
    r = svc.answer("punishment for murder?")
    assert [c.id for c in r.chunks] == [103] and r.answer.answerable
    assert r.trace["grades"][0]["relevant"] == [103]


def test_crag_rewrites_then_refuses_without_generating():
    gen = FakeLLM({"LLMAnswer": []})                     # would fail if the generator were called
    q = FakeLLM({"Grades": [Grades(relevant_ids=[])] * 3}, text=["goods and services tax rate", "GST motor car"])
    retriever = FakeRetriever([chunk(5)], crag={"enabled": True, "max_retries": 2})
    r = RAGService(retriever, llm=gen, query_llm=q).answer("What is the GST on cars?")
    assert not r.answer.answerable and r.answer.answer == NOT_COVERED
    assert r.trace["refused_by"] == "crag" and len(r.trace["grades"]) == 3
    assert len(retriever.seen) == 3 and "LLMAnswer" not in gen.calls


def test_crag_refuses_early_when_rewrite_repeats_a_tried_query():
    q = FakeLLM({"Grades": [Grades(relevant_ids=[])] * 3}, text="What is the GST on cars?")
    retriever = FakeRetriever([chunk(5)], crag={"enabled": True, "max_retries": 2})
    r = RAGService(retriever, llm=FakeLLM(), query_llm=q).answer("What is the GST on cars?")
    assert r.trace["refused_by"] == "crag" and len(retriever.seen) == 1


def test_crag_retry_drops_act_filter_and_can_recover():
    plan = QueryPlan(route="law", acts=["constitution"])
    q = FakeLLM({"QueryPlan": plan, "Grades": [Grades(relevant_ids=[]), Grades(relevant_ids=[1])]},
                text="punishment for murder")
    retriever = FakeRetriever([S103], router={"enabled": True}, crag={"enabled": True})
    gen = FakeLLM({"LLMAnswer": [good_answer()]})
    r = RAGService(retriever, llm=gen, query_llm=q).answer("Under the Constitution, what is the punishment for murder?")
    assert retriever.seen[0]["filters"].acts == ["constitution"] and retriever.seen[1]["filters"] is None
    assert r.answer.answerable and r.trace["rewrites"] == ["punishment for murder"]


def test_chitchat_route_skips_retrieval():
    q = FakeLLM({"QueryPlan": QueryPlan(route="chitchat")})
    retriever = FakeRetriever([S103], router={"enabled": True})
    gen = FakeLLM(text="Hi! Ask me about Indian criminal law or the Constitution.")
    r = RAGService(retriever, llm=gen, query_llm=q).answer("hello there")
    assert retriever.seen == [] and r.answer.answer.startswith("Hi!") and r.chunks == []
