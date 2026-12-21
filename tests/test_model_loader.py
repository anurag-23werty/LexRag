"""LLM provider selection and OpenRouter request settings. No network."""
import json

import httpx
import pytest

from lexrag.generation.answer import generate_grounded
from lexrag.model.models import LLMAnswer
from lexrag.query.llm_call import is_infra_error
from lexrag.retrieval.types import RetrievedChunk
from lexrag.utils import model_loader
from lexrag.utils.model_loader import ModelLoader


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(model_loader, "load_dotenv", lambda *a, **k: None)
    for k in ("apikeyliveclass", "OPENROUTER_API_KEY", "GROQ_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc-test")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-test")
    return monkeypatch


def test_free_provider_is_the_default_and_paid_is_opt_in(env):
    env.setenv("OPENROUTER_API_KEY", "o-test")
    assert ModelLoader().api_key_mgr.default_llm_provider() == "openrouter"
    env.setenv("GROQ_API_KEY", "g-test")
    assert ModelLoader().api_key_mgr.default_llm_provider() == "groq"
    env.setenv("LLM_PROVIDER", "openrouter")
    assert ModelLoader().api_key_mgr.default_llm_provider() == "openrouter"


def test_some_llm_key_is_required(env):
    with pytest.raises(Exception, match="Missing API keys"):
        ModelLoader()


@pytest.mark.parametrize("model,reasoning", [("openai/gpt-oss-20b", {"effort": "low"}),
                                             ("qwen/qwen3.8-27b", {"enabled": False})])
def test_openrouter_pins_hosts(env, model, reasoning):
    env.setenv("OPENROUTER_API_KEY", "o-test")
    llm = ModelLoader().load_llm(model_name=model, max_tokens=900)
    assert llm.openai_api_base == "https://openrouter.ai/api/v1"
    body = llm.extra_body
    assert body["max_tokens"] == 900 and body["reasoning"] == reasoning
    assert body["provider"]["order"] and body["provider"]["allow_fallbacks"] is False


def test_function_calling_fallback_sends_only_supported_parameters(env):
    env.setenv("OPENROUTER_API_KEY", "o-test")
    chain = ModelLoader().load_llm().with_structured_output(LLMAnswer, method="function_calling", include_raw=True)
    bound = chain.steps[0].steps__["raw"]
    assert "parallel_tool_calls" not in bound.kwargs and bound.kwargs["tools"]


@pytest.mark.parametrize("msg,infra", [
    ("APIStatusError: Error code: 402 - Insufficient credits", True),
    ("AuthenticationError: Error code: 401 - No auth", True),
    ("ValueError: {'message': 'Provider returned error', 'code': 502}", True),
    ("BadRequestError: Error code: 400 - json_validate_failed", False),
])
def test_out_of_credit_is_an_outage_not_a_refusal(msg, infra):
    assert is_infra_error(msg) is infra


MAIN, BACKUP = "openai/gpt-oss-20b", "openai/gpt-oss-120b"
GOOD = {"answerable": True, "answer": "Untouchability is abolished [1].", "confidence": "high",
        "citations": [{"source": 1, "quote": "Untouchability is abolished and its practice is forbidden"}]}


def fake_groq(monkeypatch, main_status: int) -> list[str]:
    """Real ChatGroq clients over a fake network: the main model returns `main_status`, the backup answers."""
    seen: list[str] = []

    def handle(self, request):
        model = json.loads(request.read())["model"]
        seen.append(model)
        if model == MAIN and main_status != 200:
            return httpx.Response(main_status, json={"error": {"message": "nope"}}, headers={"retry-after": "55"},
                                  request=request)
        return httpx.Response(200, request=request, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(GOOD)}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    return seen


def ask(llm):
    chunk = RetrievedChunk(id=1, content="Untouchability is abolished and its practice is forbidden.",
                           refs=["constitution/article-17"], structure_path="Article 17",
                           act="constitution", page=1)
    return generate_grounded(llm, "Is untouchability legal?", [chunk])


@pytest.mark.parametrize("status", [429, 503])
def test_serving_llm_switches_to_backup_without_waiting(env, status):
    env.setenv("GROQ_API_KEY", "g-test")
    seen = fake_groq(env, status)
    answer, stats = ask(ModelLoader().load_serving_llm())
    assert answer.grounded and seen == [MAIN, BACKUP] and stats.model == BACKUP


def test_serving_llm_uses_main_model_when_healthy(env):
    env.setenv("GROQ_API_KEY", "g-test")
    seen = fake_groq(env, 200)
    _, stats = ask(ModelLoader().load_serving_llm())
    assert seen == [MAIN] and stats.model == MAIN


def test_eval_llm_never_switches_model(env):
    env.setenv("GROQ_API_KEY", "g-test")
    seen = fake_groq(env, 429)
    with pytest.raises(Exception, match="429"):
        ask(ModelLoader().load_llm(max_retries=0))
    assert set(seen) == {MAIN}
