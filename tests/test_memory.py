"""Long-term memory: off until turned on, one account only, never in shared caches, gone when deleted.
Fake LLM and embedder; needs Postgres."""
import pytest
from sqlalchemy import text
from test_api import client, events, pytestmark, sid  # noqa: F401
from test_auth import api, ask, bearer  # noqa: F401
from test_query import S103, FakeLLM, FakeRetriever, good_answer

from lexrag import memory
from lexrag.db import repo
from lexrag.db.session import get_engine
from lexrag.memory import Change, Changes
from lexrag.query.rewrite import PersonalQuestion

ALICE, BOB = bearer("alice"), bearer("bob")


class FakeEmbedder:
    """Texts that share a topic word point the same way."""
    def __init__(self):
        self.down = False

    def embed_uncached(self, texts, query=False):
        if self.down:
            raise RuntimeError("down")
        return [[1.0 if w in t.lower() else 0.001 for w in ("bail", "rent")] + [0.001] * 1022 for t in texts]


class Recorder(FakeLLM):
    """Also keeps the exact prompts, to check what the model is told."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.prompts = []

    def with_structured_output(self, schema, **k):
        from langchain_core.runnables import RunnableLambda

        inner = super().with_structured_output(schema, **k)
        return RunnableLambda(lambda p: (self.prompts.append(p.to_string()), inner.invoke(p))[1])

    def __call__(self, p):
        self.prompts.append(p.to_string())
        return super().__call__(p)


def add(fact):
    return Changes(changes=[Change(action="add", id=0, fact=fact)])


@pytest.fixture
def mem(api, monkeypatch):  # noqa: F811
    """The API with a scripted memory model: set `mem.learns` to what it returns next."""
    from types import SimpleNamespace

    from lexrag.generation.service import RAGService

    retriever = FakeRetriever([S103])
    retriever._embedder = FakeEmbedder()
    writer = Recorder({"LLMAnswer": [good_answer() for _ in range(20)],
                       "PersonalQuestion": PersonalQuestion(needed=[1], question="Can a person accused of theft get bail?")})
    learner = Recorder({"Changes": []})
    service = RAGService(retriever, llm=writer, query_llm=FakeLLM())
    monkeypatch.setattr("api.routes.chat.get_service", lambda p: service)
    monkeypatch.setattr("api.routes.chat.memory_llm", lambda: learner)

    def say(message, headers=ALICE, learn=None, session=None):
        learner.by_schema["Changes"] = [learn or Changes(changes=[])]
        s = session or sid()
        r = api.post("/api/chat", json={"session_id": s, "message": message}, headers=headers)
        return s, dict(events(r))
    return SimpleNamespace(api=api, say=say, writer=writer, learner=learner, retriever=retriever,
                           on=lambda h=ALICE: api.put("/api/memory", json={"on": True}, headers=h),
                           facts=lambda h=ALICE: [f["fact"] for f in api.get("/api/memory", headers=h).json()["facts"]])


@pytest.mark.parametrize(("message", "personal"), [
    ("Can I get bail?", True), ("my landlord kept the deposit", True), ("I’m accused of theft", True),
    ("Remember that the hearing is on 4 January", True), ("mera FIR nahi likh rahe", True),
    ("What is the punishment for theft?", False), ("Tell me about Article 21", False),
    ("What does Part I of the Constitution say?", False), ("Explain section 2(i) of the BNS", False),
])
def test_only_personal_messages_involve_memory(message, personal):
    assert memory.is_personal(message) is personal


@pytest.mark.parametrize(("fact", "kept"), [
    ("Filed an FIR on 12-05-2025 under section 303", True), ("Was arrested on 2025-05-12", True),
    ("Paid a deposit of Rs 50,000 in 2024", True),
    ("Phone is 98765 43210", False), ("Aadhaar is 1234-5678-9012", False), ("Email is a@b.com", False),
])
def test_identifiers_are_dropped_even_if_the_model_returns_them(mem, fact, kept):
    mem.on()
    mem.say("remember this about me", learn=add(fact))
    assert mem.facts() == ([fact] if kept else [])


def test_off_until_turned_on_and_needs_an_account(mem):
    assert mem.api.get("/api/memory", headers=ALICE).json() == {"on": False, "facts": []}
    _, ev = mem.say("I am a tenant", learn=add("Is a tenant"))
    assert "memory" not in ev and not mem.learner.calls and mem.facts() == []
    mem.say("I am a tenant", headers={}, learn=add("Is a tenant"))
    assert not mem.learner.calls
    for method, path in (("GET", ""), ("PUT", ""), ("DELETE", ""), ("DELETE", "/1")):
        assert mem.api.request(method, f"/api/memory{path}", json={"on": True} if method == "PUT" else None).status_code == 401


def test_learned_then_used_in_another_conversation(mem):
    mem.on()
    _, ev = mem.say("I have been charged with theft", learn=add("Is accused of theft"))
    assert ev["memory"] == {"saved": ["Is accused of theft"], "forgotten": 0} and "memory" not in ev["answer"]["trace"]

    s, ev = mem.say("Can I get bail?")
    assert mem.retriever.seen[-1]["queries"] == ["Can a person accused of theft get bail?"]     # searched with the detail
    assert "- Is accused of theft" in mem.writer.prompts[-1] and "not a source" in mem.writer.prompts[-1]
    assert ev["answer"]["trace"]["memory"] == 1
    assert "accused of theft" not in str(repo.messages(s)[-1]["trace"])

    mem.say("What is the punishment for theft?")                         # a general question is untouched
    assert mem.retriever.seen[-1]["queries"] == ["What is the punishment for theft?"]
    assert "Is accused" not in mem.writer.prompts[-1]


@pytest.mark.parametrize("needed", [[], [7], [0]])
def test_details_that_do_not_matter_are_not_used(mem, needed):
    mem.on()
    mem.say("I am accused", learn=add("Is accused of theft"))
    mem.writer.by_schema["PersonalQuestion"] = PersonalQuestion(needed=needed, question="May an accused thief record a boss?")
    _, ev = mem.say("Can I record my boss?")
    assert mem.retriever.seen[-1]["queries"] == ["Can I record my boss?"]       # whatever the model wrote
    assert "Is accused of theft" not in mem.writer.prompts[-1] and "memory" not in ev["answer"]["trace"]


def test_a_refusal_because_of_a_detail_is_answered_again_without_it(mem):
    from lexrag.model.models import LLMAnswer

    mem.on()
    mem.say("I am accused", learn=add("Is accused of theft"))
    no = LLMAnswer(answerable=False, answer="", citations=[], confidence="low")
    mem.writer.by_schema["LLMAnswer"] = [no, good_answer()]
    s, ev = mem.say("Can I get bail?")
    assert ev["answer"]["answer"]["answerable"] and "Is accused of theft" not in mem.writer.prompts[-1]
    assert not {"memory", "personal"} & set(ev["answer"]["trace"])
    assert "accused of theft" not in str(repo.messages(s)[-1]["trace"])


def test_one_account_never_sees_or_changes_anothers(mem):
    for h in (ALICE, BOB):
        mem.on(h)
    mem.say("I run a tea stall in Puri", learn=add("Runs a tea stall in Puri"))
    [fact] = mem.api.get("/api/memory", headers=ALICE).json()["facts"]
    assert mem.facts(BOB) == []
    mem.say("Can I be evicted?", headers=BOB)
    assert "Runs a tea stall in Puri" not in str(mem.writer.prompts[-1]) + str(mem.learner.prompts[-1])
    for action in ("update", "forget"):                                  # even if the model names her fact's id
        mem.say("forget my note", headers=BOB, learn=Changes(changes=[Change(action=action, id=fact["id"], fact="x")]))
    assert mem.api.delete(f"/api/memory/{fact['id']}", headers=BOB).status_code == 404
    mem.api.delete("/api/memory", headers=BOB)
    assert mem.facts() == ["Runs a tea stall in Puri"] and mem.facts(BOB) == []


def test_update_forget_and_turning_off(mem):
    mem.on()
    mem.say("I am on trial", learn=add("Is on trial"))
    [f] = mem.api.get("/api/memory", headers=ALICE).json()["facts"]
    mem.say("I was acquitted", learn=Changes(changes=[Change(action="update", id=f["id"], fact="Was acquitted")]))
    assert mem.facts() == ["Was acquitted"]
    mem.api.put("/api/memory", json={"on": False}, headers=ALICE)
    calls = len(mem.learner.calls)
    _, ev = mem.say("Can I appeal?")
    assert "memory" not in ev["answer"]["trace"] and len(mem.learner.calls) == calls and mem.facts() == ["Was acquitted"]
    mem.on()
    _, ev = mem.say("forget my trial", learn=Changes(changes=[Change(action="forget", id=f["id"], fact="")]))
    assert ev["memory"] == {"saved": [], "forgotten": 1} and mem.facts() == []


def test_deleted_with_its_conversation_and_with_the_account(mem):
    mem.on()
    first, _ = mem.say("I am a tenant", learn=add("Is a tenant"))
    mem.say("I live in Odisha", learn=add("Lives in Odisha"))
    mem.api.delete(f"/api/conversations/{first}", headers=ALICE)
    assert mem.facts() == ["Lives in Odisha"]
    mem.api.delete("/api/me", headers=ALICE)
    with get_engine().connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM memories WHERE user_id = 'alice'")).scalar() == 0
    assert mem.api.get("/api/memory", headers=ALICE).json() == {"on": False, "facts": []}


def test_personal_details_stay_out_of_shared_caches(mem, monkeypatch):
    monkeypatch.setenv("LEXRAG_QUERY_CACHE", "1")
    monkeypatch.setenv("LEXRAG_ANSWER_CACHE", "1")
    written = []
    monkeypatch.setattr("lexrag.utils.llm_cache.put", lambda key, kind, value: written.append((kind, value)))
    mem.on()
    mem.say("I am a tenant", learn=add("Is a tenant"))                   # no facts yet: a clean answer may be shared
    written.clear()
    mem.say("Can I be evicted?", learn=add("Faces eviction"))
    assert written == [] and set(mem.facts()) == {"Is a tenant", "Faces eviction"}


def test_many_facts_closest_chosen_and_capped(mem, monkeypatch):
    monkeypatch.setattr(memory, "MAX_FACTS", 12)
    mem.on()
    for i in range(14):
        mem.say("about me", learn=add("Applied for bail once" if i == 3 else f"Pays rent of {i} thousand"))
    assert len(mem.facts()) == 12 and "Pays rent of 0 thousand" not in mem.facts()
    embedder = mem.retriever.embedder
    assert memory.recall("alice", "Will I get bail?", embedder)[0] == "Applied for bail once"
    embedder.down = True
    assert memory.recall("alice", "Will I get bail?", embedder)[0] == "Pays rent of 13 thousand"


def test_memory_problems_never_break_an_answer(mem, monkeypatch):
    mem.on()
    mem.retriever.embedder.down = True
    mem.say("I am a tenant", learn=add("Is a tenant"))
    assert mem.facts() == ["Is a tenant"]                                # saved without its vector
    monkeypatch.setattr("lexrag.memory.facts", lambda u: 1 / 0)
    _, ev = mem.say("Can I be evicted?")
    assert ev["answer"]["answer"]["grounded"] and "memory" not in ev
