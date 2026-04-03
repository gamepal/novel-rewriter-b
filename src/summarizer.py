from __future__ import annotations

import json
import logging

from src.llm.base import LLMAdapter
from src.models import RawChapter, ChunkSummary, BookStructure, CharacterInfo
from src.prompts import chunk_summary_prompt, structure_synthesis_prompt, merge_summaries_prompt

logger = logging.getLogger(__name__)

_TOKENS_PER_CHAR = 1.5


async def create_chunk_summaries(
    llm: LLMAdapter,
    chapters: list[RawChapter],
    chunks: list[list[int]],
) -> list[ChunkSummary]:
    """Stage 2: Generate structured summaries for each chunk of chapters."""
    chapter_map = {ch.index: ch for ch in chapters}
    summaries: list[ChunkSummary] = []

    for chunk_idx, chapter_indices in enumerate(chunks):
        chunk_parts = []
        titles = []
        for ci in chapter_indices:
            ch = chapter_map[ci]
            chunk_parts.append(f"=== {ch.title} ===\n{ch.content}")
            titles.append(ch.title)
        chunk_text = "\n\n".join(chunk_parts)

        messages = chunk_summary_prompt(chunk_text, titles)
        data = await llm.chat_json(messages, max_tokens=4096, temperature=0.0)

        summary = ChunkSummary(
            chunk_index=chunk_idx,
            covered_chapters=chapter_indices,
            plot_events=data.get("plot_events", []),
            characters=[CharacterInfo(**c) for c in data.get("characters", [])],
            world_settings=data.get("world_settings", []),
            foreshadowing=data.get("foreshadowing", []),
            emotional_arc=data.get("emotional_arc", ""),
            summary=data.get("summary", ""),
        )
        summaries.append(summary)
        logger.info(f"Chunk {chunk_idx + 1}/{len(chunks)} summarized")

    return summaries


def _summaries_to_text(summaries: list[ChunkSummary]) -> str:
    parts = []
    for s in summaries:
        parts.append(json.dumps(s.model_dump(), ensure_ascii=False, indent=2))
    return "\n---\n".join(parts)


async def _recursive_merge(
    llm: LLMAdapter,
    summaries: list[ChunkSummary],
    max_tokens: int,
) -> list[ChunkSummary]:
    text = _summaries_to_text(summaries)
    estimated_tokens = int(len(text) * _TOKENS_PER_CHAR)

    if estimated_tokens <= max_tokens:
        return summaries

    group_size = max(2, len(summaries) // 3)
    merged: list[ChunkSummary] = []

    for i in range(0, len(summaries), group_size):
        group = summaries[i:i + group_size]
        group_text = _summaries_to_text(group)
        messages = merge_summaries_prompt(group_text)
        data = await llm.chat_json(messages, max_tokens=4096, temperature=0.0)

        all_covered = []
        for s in group:
            all_covered.extend(s.covered_chapters)

        merged_summary = ChunkSummary(
            chunk_index=len(merged),
            covered_chapters=sorted(set(all_covered)),
            plot_events=data.get("plot_events", []),
            characters=[CharacterInfo(**c) for c in data.get("characters", [])],
            world_settings=data.get("world_settings", []),
            foreshadowing=data.get("foreshadowing", []),
            emotional_arc=data.get("emotional_arc", ""),
            summary=data.get("summary", ""),
        )
        merged.append(merged_summary)

    return await _recursive_merge(llm, merged, max_tokens)


async def synthesize_book_structure(
    llm: LLMAdapter,
    summaries: list[ChunkSummary],
    max_tokens: int = 100000,
) -> BookStructure:
    merged = await _recursive_merge(llm, summaries, max_tokens)
    summaries_text = _summaries_to_text(merged)
    messages = structure_synthesis_prompt(summaries_text)
    data = await llm.chat_json(messages, max_tokens=8192, temperature=0.0)
    return BookStructure(**data)
