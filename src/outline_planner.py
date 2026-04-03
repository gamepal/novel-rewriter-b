from __future__ import annotations

import json
import logging

from src.llm.base import LLMAdapter
from src.models import BookStructure, Outline, OutlineChapter
from src.prompts import outline_prompt

logger = logging.getLogger(__name__)


async def generate_outline(llm: LLMAdapter, structure: BookStructure) -> Outline:
    structure_json = json.dumps(structure.model_dump(), ensure_ascii=False, indent=2)
    messages = outline_prompt(structure_json)
    data = await llm.chat_json(messages, max_tokens=16384, temperature=0.0)
    chapters = [OutlineChapter(**ch) for ch in data["chapters"]]
    logger.info(f"Generated outline with {len(chapters)} chapters")
    return Outline(chapters=chapters)
