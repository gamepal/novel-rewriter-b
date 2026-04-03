from __future__ import annotations

import asyncio
import logging
from anthropic import AsyncAnthropic

from src.llm.base import LLMAdapter

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 2


class AnthropicAdapter(LLMAdapter):
    def __init__(self, api_key: str, model: str):
        self._model = model
        self._client = AsyncAnthropic(api_key=api_key)

    async def chat(self, messages: list[dict], max_tokens: int = 4096, temperature: float = 0.7) -> str:
        # Anthropic requires system message to be separate
        system = ""
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            else:
                chat_messages.append(msg)

        last_error = None
        for attempt in range(_MAX_RETRIES):
            try:
                kwargs = {
                    "model": self._model,
                    "messages": chat_messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                if system:
                    kwargs["system"] = system
                response = await self._client.messages.create(**kwargs)
                return response.content[0].text
            except Exception as e:
                last_error = e
                delay = _RETRY_BASE_DELAY ** (attempt + 1)
                logger.warning(f"Anthropic API attempt {attempt + 1} failed: {e}, retrying in {delay}s")
                await asyncio.sleep(delay)
        raise last_error
