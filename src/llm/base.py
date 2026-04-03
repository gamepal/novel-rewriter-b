from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod


class LLMAdapter(ABC):
    @abstractmethod
    async def chat(self, messages: list[dict], max_tokens: int = 4096, temperature: float = 0.7) -> str:
        """Send messages and return the text response."""
        ...

    async def chat_json(self, messages: list[dict], max_tokens: int = 4096, temperature: float = 0.0) -> dict:
        """Send messages and parse the response as JSON."""
        text = await self.chat(messages, max_tokens, temperature)
        # Strip markdown code fences if present
        text = text.strip()
        fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()
        return json.loads(text)
