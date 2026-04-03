from __future__ import annotations

import json
import logging

from src.llm.base import LLMAdapter
from src.models import (
    OutlineChapter, RawChapter, BookStructure, RollingSummary,
    ChapterSummaryEntry, ChunkSummary,
)
from src.prompts import rewrite_chapter_prompt, chapter_summary_prompt

logger = logging.getLogger(__name__)


def _build_book_settings(structure: BookStructure) -> str:
    chars = "\n".join(
        f"- {cp.name}：{cp.description}（{cp.arc}）"
        for cp in structure.character_profiles
    )
    settings = "\n".join(f"- {s}" for s in structure.world_building)
    return f"【人物】\n{chars}\n\n【世界观】\n{settings}"


async def rewrite_chapter(
    llm: LLMAdapter,
    outline_chapter: OutlineChapter,
    source_chapters: list[RawChapter],
    structure: BookStructure,
    rolling_summary: RollingSummary | None,
    chunk_summaries: list[ChunkSummary] | None = None,
) -> str:
    book_settings = _build_book_settings(structure)

    source_text_parts = [f"=== {ch.title} ===\n{ch.content}" for ch in source_chapters]
    source_text = "\n\n".join(source_text_parts)

    if len(source_text) > 50000 and chunk_summaries:
        relevant_indices = set(outline_chapter.source_chapters)
        relevant_summaries = [
            s for s in chunk_summaries
            if set(s.covered_chapters) & relevant_indices
        ]
        summary_parts = [s.summary for s in relevant_summaries]
        style_snippets = [ch.content[:2000] for ch in source_chapters[:3]]
        source_text = (
            "【原文摘要】\n" + "\n".join(summary_parts) +
            "\n\n【原文风格参考片段】\n" + "\n---\n".join(style_snippets)
        )

    messages = rewrite_chapter_prompt(
        outline_chapter, source_text, book_settings,
        rolling_summary, structure.writing_style,
    )

    result = await llm.chat(messages, max_tokens=4096, temperature=0.7)
    target = outline_chapter.target_words

    if abs(len(result) - target) > target * 0.2:
        logger.warning(
            f"Chapter {outline_chapter.chapter}: got {len(result)} chars, "
            f"target {target}. Retrying with emphasis."
        )
        messages[-1]["content"] += f"\n\n【重要提醒】请严格控制在{target}字左右！上次输出为{len(result)}字，偏差过大。"
        result = await llm.chat(messages, max_tokens=4096, temperature=0.7)

    return result


async def generate_chapter_summary(llm: LLMAdapter, chapter_text: str, chapter_number: int) -> str:
    messages = chapter_summary_prompt(chapter_text, chapter_number)
    return await llm.chat(messages, max_tokens=512, temperature=0.0)


def update_rolling_summary(
    current: RollingSummary,
    new_entry: ChapterSummaryEntry,
    compress_threshold: int = 5,
) -> RollingSummary:
    recent = list(current.recent) + [new_entry]
    compressed = current.compressed

    if len(recent) > compress_threshold:
        oldest = recent.pop(0)
        if compressed:
            compressed = f"{compressed}\n第{oldest.chapter}章：{oldest.summary}"
        else:
            compressed = f"第{oldest.chapter}章：{oldest.summary}"

    return RollingSummary(recent=recent, compressed=compressed)
