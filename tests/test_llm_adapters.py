import json
import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from src.llm.base import LLMAdapter
from src.llm.openai_compat import OpenAICompatAdapter
from src.llm.anthropic_adapter import AnthropicAdapter
from src.llm import create_adapter
from src.models import ProviderType


def test_base_adapter_is_abstract():
    with pytest.raises(TypeError):
        LLMAdapter()


@pytest.mark.asyncio
async def test_openai_compat_adapter_chat():
    adapter = OpenAICompatAdapter(api_key="sk-test", base_url="https://api.openai.com/v1", model="gpt-4o")
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "测试回复"
    with patch.object(adapter._client.chat.completions, "create", new_callable=AsyncMock, return_value=mock_response):
        result = await adapter.chat(
            messages=[{"role": "user", "content": "你好"}],
            max_tokens=100,
            temperature=0.7,
        )
    assert result == "测试回复"


@pytest.mark.asyncio
async def test_anthropic_adapter_chat():
    adapter = AnthropicAdapter(api_key="sk-test", model="claude-sonnet-4-20250514")
    mock_response = MagicMock()
    mock_response.content = [MagicMock()]
    mock_response.content[0].text = "Claude回复"
    with patch.object(adapter._client.messages, "create", new_callable=AsyncMock, return_value=mock_response):
        result = await adapter.chat(
            messages=[{"role": "user", "content": "你好"}],
            max_tokens=100,
            temperature=0.7,
        )
    assert result == "Claude回复"


def test_create_adapter_openai():
    adapter = create_adapter(ProviderType.OPENAI_COMPAT, api_key="sk-test", base_url="https://api.openai.com/v1", model="gpt-4o")
    assert isinstance(adapter, OpenAICompatAdapter)


def test_create_adapter_anthropic():
    adapter = create_adapter(ProviderType.ANTHROPIC, api_key="sk-test", model="claude-sonnet-4-20250514")
    assert isinstance(adapter, AnthropicAdapter)


@pytest.mark.asyncio
async def test_openai_compat_adapter_chat_json():
    """Test chat_json parses JSON from response."""
    adapter = OpenAICompatAdapter(api_key="sk-test", base_url="https://api.openai.com/v1", model="gpt-4o")
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = '```json\n{"key": "value"}\n```'
    with patch.object(adapter._client.chat.completions, "create", new_callable=AsyncMock, return_value=mock_response):
        result = await adapter.chat_json(
            messages=[{"role": "user", "content": "返回JSON"}],
            max_tokens=100,
            temperature=0.0,
        )
    assert result == {"key": "value"}
