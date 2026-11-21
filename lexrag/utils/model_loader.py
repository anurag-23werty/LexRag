import os
import sys
import json
from dotenv import load_dotenv
from lexrag.utils.config_loader import load_config
from langchain_mistralai import MistralAIEmbeddings
from langchain_groq import ChatGroq
from lexrag.logger.custom_logger import GLOBAL_LOGGER as log
from lexrag.exceptions.custom_exception import DocumentPortalException

class ApiKeyManager:
    REQUIRED_KEYS = ["GROQ_API_KEY","MISTRAL_API_KEY"]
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

        for key in self.REQUIRED_KEYS:
            if not self.api_keys.get(key):
                env_val = os.getenv(key)
                if env_val:
                    self.api_keys[key] = env_val
                    log.info(f"Loaded {key} from individual env var")
        missing = [k for k in self.REQUIRED_KEYS if not self.api_keys.get(k)]
        if missing:
            log.error("Missing required API keys", missing_keys=missing)
            raise DocumentPortalException("Missing API keys", sys)

        log.info("API keys loaded", keys={k: v[:6] + "..." for k, v in self.api_keys.items()})
    def get(self,key:str)->str:
        val = self.api_keys.get(key)
        if not val:
            raise KeyError(f"API key for {key} is missing")
        return val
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
            model_name = self.config["embedding_model"]["model_name"]
            log.info("Loading embedding model", model=model_name)
            return MistralAIEmbeddings(model=model_name,
                                       api_key=self.api_key_mgr.get("MISTRAL_API_KEY"))
        except Exception as e:
            log.error("Error loading embedding model", error=str(e))
            raise DocumentPortalException("Failed to load embedding model", sys)
    def load_llm(self, provider_key: str | None = None, model_name: str | None = None,
                 temperature: float | None = None, max_tokens: int | None = None,
                 reasoning_effort: str | None = None):
        """
        Load and return the configured LLM model. Arguments override config.yaml (used by pipeline
        configs and by the eval judge, which must be a different model from the generator).
        """
        llm_block = self.config["llm"]
        provider_key = provider_key or os.getenv("LLM_PROVIDER", "groq")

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
                max_retries=4,
                **extra,
            )

        # elif provider == "openai":
        #     return ChatOpenAI(
        #         model=model_name,
        #         api_key=self.api_key_mgr.get("OPENAI_API_KEY"),
        #         temperature=temperature,
        #         max_tokens=max_tokens
        #     )

        else:
            log.error("Unsupported LLM provider", provider=provider)
            raise ValueError(f"Unsupported LLM provider: {provider}")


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

