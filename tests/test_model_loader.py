"""LLM provider selection and OpenRouter request settings. No network."""
import pytest

from lexrag.model.models import LLMAnswer
from lexrag.query.llm_call import is_infra_error
from lexrag.utils import model_loader
from lexrag.utils.model_loader import ModelLoader


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(model_loader, "load_dotenv", lambda *a, **k: None)
    for k in ("apikeyliveclass", "OPENROUTER_API_KEY", "GROQ_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MISTRAL_API_KEY", "m-test")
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
