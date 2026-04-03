from __future__ import annotations

import asyncio
import logging
from openai import AsyncOpenAI

from src.llm.base import LLMAdapter

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 2


class OpenAICompatAdapter(LLMAdapter):
    def __init__(self, api_key: str, model: str, base_url: str = ""):
        self._model = model
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncOpenAI(**kwargs)

    async def chat(self, messages: list[dict], max_tokens: int = 4096, temperature: float = 0.7) -> str:
        last_error = None
        for attempt in range(_MAX_RETRIES):
            try:
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                return response.choices[0].message.content
            except Exception as e:
                last_error = e
                delay = _RETRY_BASE_DELAY ** (attempt + 1)
                logger.warning(f"OpenAI API attempt {attempt + 1} failed: {e}, retrying in {delay}s")
                await asyncio.sleep(delay)
        raise last_error
