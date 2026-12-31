import os
import sys
import json
from dotenv import load_dotenv
from lexrag.utils.config_loader import load_config
from groq import APIConnectionError, InternalServerError, RateLimitError
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from lexrag.logger.custom_logger import GLOBAL_LOGGER as log
from lexrag.exceptions.custom_exception import DocumentPortalException

GROQ_OUTAGES = (RateLimitError, APIConnectionError, InternalServerError)     # timeouts are connection errors


class ApiKeyManager:
    REQUIRED_KEYS = ["CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"]
    LLM_KEYS = ["GROQ_API_KEY", "OPENROUTER_API_KEY"]     # at least one; the first one present is the default provider
    def __init__(self):
        self.api_keys = {}
        raw = os.getenv("apikeyliveclass")
        if raw:
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("API_KEYS is not a valid JSON object")
                self.api_keys = parsed
                log.info("Loaded API_KEYS from ECS secret")
            except Exception as e:
                log.warning("Failed to parse API_KEYS as JSON", error=str(e))

        for key in self.REQUIRED_KEYS + self.LLM_KEYS:
            if not self.api_keys.get(key):
                env_val = (os.getenv(key) or "").strip()  # a pasted key often ends in spaces or a newline
                if env_val:
                    self.api_keys[key] = env_val
                    log.info(f"Loaded {key} from individual env var")
        missing = [k for k in self.REQUIRED_KEYS if not self.api_keys.get(k)]
        if not any(self.api_keys.get(k) for k in self.LLM_KEYS):
            missing.append(" or ".join(self.LLM_KEYS))
        if missing:
            log.error("Missing required API keys", missing_keys=missing)
            raise DocumentPortalException("Missing API keys", sys)

        log.info("API keys loaded", keys={k: v[:6] + "..." for k, v in self.api_keys.items()})
    def get(self,key:str)->str:
        val = self.api_keys.get(key)
        if not val:
            raise KeyError(f"API key for {key} is missing")
        return val
    def default_llm_provider(self) -> str:
        """LLM_PROVIDER if set, else Groq (free tier) when its key is present, else OpenRouter (paid)."""
        return os.getenv("LLM_PROVIDER") or ("groq" if self.api_keys.get("GROQ_API_KEY") else "openrouter")


class ModelLoader:
    def __init__(self):
        if os.getenv("ENV","local").lower() != "production":
            load_dotenv()
            log.info("Running in LOCAL mode: .env loaded")
        else:
            log.info("Running in PRODUCTION mode")
        
        self.api_key_mgr = ApiKeyManager()
        self.config = load_config()
        log.info("YAML config loaded", config_keys=list(self.config.keys()))

    def load_embeddings(self):
        try:
            from lexrag.ingestion.cloudflare import CloudflareEmbeddings

            cfg = self.config["embedding_model"]
            log.info("Loading embedding model", model=cfg["model_name"])
            return CloudflareEmbeddings(self.api_key_mgr.get("CLOUDFLARE_ACCOUNT_ID"),
                                        self.api_key_mgr.get("CLOUDFLARE_API_TOKEN"), cfg["model_name"],
                                        cfg["query_instruction"], cfg["dimensions"])
        except Exception as e:
            log.error("Error loading embedding model", error=str(e))
            raise DocumentPortalException("Failed to load embedding model", sys)
    def load_llm(self, provider_key: str | None = None, model_name: str | None = None,
                 temperature: float | None = None, max_tokens: int | None = None,
                 reasoning_effort: str | None = None, max_retries: int | None = None):
        """
        Load and return the configured LLM model. Arguments override config.yaml (used by pipeline
        configs and by the eval judge, which must be a different model from the generator).
        """
        llm_block = self.config["llm"]
        provider_key = provider_key or self.api_key_mgr.default_llm_provider()

        if provider_key not in llm_block:
            log.error("LLM provider not found in config", provider=provider_key)
            raise ValueError(f"LLM provider '{provider_key}' not found in config")

        llm_config = llm_block[provider_key]
        provider = llm_config.get("provider")
        model_name = model_name or llm_config.get("model_name")
        temperature = llm_config.get("temperature", 0.2) if temperature is None else temperature
        max_tokens = max_tokens or llm_config.get("max_output_tokens", 2048)
        reasoning_effort = reasoning_effort or llm_config.get("reasoning_effort")

        log.info("Loading LLM", provider=provider, model=model_name)

        

        if provider == "groq":
            extra = {"reasoning_effort": reasoning_effort} if reasoning_effort and "gpt-oss" in model_name else {}
            return ChatGroq(
                model=model_name,
                api_key=self.api_key_mgr.get("GROQ_API_KEY"), #type: ignore
                temperature=temperature,
                max_tokens=max_tokens,
                max_retries=4 if max_retries is None else max_retries,
                **extra,
            )

        elif provider == "openrouter":
            # max_tokens goes in extra_body: ChatOpenAI would rename it to max_completion_tokens, which most hosts
            # don't list, and require_parameters would then rule them out.
            body = {"max_tokens": max_tokens, "provider": {
                "require_parameters": True, **(llm_config.get("routing") or {}).get(model_name, {})}}
            if "gpt-oss" in model_name:
                body["reasoning"] = {"effort": reasoning_effort or "low"}
            else:
                body["reasoning"] = {"enabled": False}
            return ChatOpenAI(
                model=model_name,
                api_key=self.api_key_mgr.get("OPENROUTER_API_KEY"), #type: ignore
                base_url="https://openrouter.ai/api/v1",
                temperature=temperature,
                timeout=llm_config.get("timeout_s", 30),
                max_retries=llm_config.get("max_retries", 3) if max_retries is None else max_retries,
                extra_body=body,
                # sent by function_calling; hosts don't list it, so require_parameters would reject them all (404)
                disabled_params={"parallel_tool_calls": None},
            )

        else:
            log.error("Unsupported LLM provider", provider=provider)
            raise ValueError(f"Unsupported LLM provider: {provider}")

    def load_serving_llm(self, provider_key: str | None = None, model_name: str | None = None,
                         temperature: float | None = None):
        """LLM for the live API: if the main model is rate-limited or down, switch to the backup model at once
        instead of waiting for the quota to reset. Bad generations (HTTP 400) are not outages and don't switch."""
        provider_key = provider_key or self.api_key_mgr.default_llm_provider()
        main_model = model_name or self.config["llm"][provider_key]["model_name"]
        backup = (self.config.get("serving", {}).get("backup_model") or {}).get(provider_key)
        if provider_key != "groq" or not backup or backup == main_model:
            return self.load_llm(provider_key, model_name, temperature)
        return self.load_llm(provider_key, main_model, temperature, max_retries=0).with_fallbacks(
            [self.load_llm(provider_key, backup, temperature)], exceptions_to_handle=GROQ_OUTAGES)


if __name__ == "__main__":
    loader = ModelLoader()

    # Test Embedding
    embeddings = loader.load_embeddings()
    print(f"Embedding Model Loaded: {embeddings}")
    result = embeddings.embed_query("what is proposed?")
    print(f"Embedding Result: {result}")

    # Test LLM
    llm = loader.load_llm()
    print(f"LLM Loaded: {llm}")
    result = llm.invoke("what is proposed?")
    print(f"LLM Result: {result.content}")

