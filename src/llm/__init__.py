from src.llm.base import LLMAdapter
from src.llm.openai_compat import OpenAICompatAdapter
from src.llm.anthropic_adapter import AnthropicAdapter
from src.models import ProviderType


def create_adapter(provider_type: ProviderType, api_key: str, model: str, base_url: str = "") -> LLMAdapter:
    if provider_type == ProviderType.OPENAI_COMPAT:
        return OpenAICompatAdapter(api_key=api_key, model=model, base_url=base_url)
    elif provider_type == ProviderType.ANTHROPIC:
        return AnthropicAdapter(api_key=api_key, model=model)
    else:
        raise ValueError(f"Unknown provider type: {provider_type}")
