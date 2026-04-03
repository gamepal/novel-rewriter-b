from __future__ import annotations

import json
from src.models import ChunkSummary, BookStructure, OutlineChapter, RollingSummary


def chunk_summary_prompt(chunk_text: str, chapter_titles: list[str]) -> list[dict]:
    """Prompt for Stage 2: extract structured summary from a chunk of chapters."""
    return [
        {
            "role": "system",
            "content": (
                "你是一位专业的文学分析师。你的任务是对小说片段进行结构化摘要提取。"
                "请严格按照要求的 JSON 格式输出。不要输出任何额外的解释文字。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"以下是小说的一个片段，包含以下章节：{', '.join(chapter_titles)}\n\n"
                f"--- 小说片段 ---\n{chunk_text}\n--- 片段结束 ---\n\n"
                "请提取以下结构化信息，以 JSON 格式输出：\n"
                "{\n"
                '  "plot_events": ["事件1描述", "事件2描述", ...],\n'
                '  "characters": [{"name": "角色名", "role": "角色定位", "first_appear": true/false, "actions": "主要行为"}],\n'
                '  "world_settings": ["设定1", "设定2", ...],\n'
                '  "foreshadowing": ["伏笔1", "伏笔2", ...],\n'
                '  "emotional_arc": "情感走向描述",\n'
                '  "summary": "300字以内的段落摘要"\n'
                "}"
            ),
        },
    ]


def structure_synthesis_prompt(summaries_text: str) -> list[dict]:
    """Prompt for Stage 3: synthesize chunk summaries into book structure."""
    return [
        {
            "role": "system",
            "content": (
                "你是一位专业的文学结构分析师。你的任务是将多个章节摘要合成为一份完整的全书结构文档。"
                "请严格按照要求的 JSON 格式输出。不要输出任何额外的解释文字。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"以下是小说各部分的结构化摘要：\n\n{summaries_text}\n\n"
                "请合成为一份全书结构文档，以 JSON 格式输出：\n"
                "{\n"
                '  "main_plot": "主线剧情概述（500字以内）",\n'
                '  "sub_plots": ["支线1概述", "支线2概述", ...],\n'
                '  "character_profiles": [{"name": "角色名", "description": "角色描述", "arc": "角色成长弧线"}],\n'
                '  "world_building": ["核心设定1", "核心设定2", ...],\n'
                '  "key_turning_points": [{"chapter_range": "章节范围", "event": "事件", "impact": "影响"}],\n'
                '  "writing_style": "原文的写作风格特征描述"\n'
                "}"
            ),
        },
    ]


def merge_summaries_prompt(summaries_text: str) -> list[dict]:
    """Prompt for intermediate merging when summaries are too large."""
    return [
        {
            "role": "system",
            "content": (
                "你是一位专业的文学分析师。请将以下多个章节摘要合并为一份更精炼的综合摘要。"
                "保留所有关键剧情事件、人物信息、设定和伏笔。以 JSON 格式输出。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"以下是需要合并的摘要：\n\n{summaries_text}\n\n"
                "请合并为一份综合摘要，以 JSON 格式输出：\n"
                "{\n"
                '  "plot_events": ["事件1", ...],\n'
                '  "characters": [{"name": "角色名", "role": "角色定位", "first_appear": false, "actions": "主要行为"}],\n'
                '  "world_settings": ["设定1", ...],\n'
                '  "foreshadowing": ["伏笔1", ...],\n'
                '  "emotional_arc": "整体情感走向",\n'
                '  "summary": "500字以内的综合摘要"\n'
                "}"
            ),
        },
    ]


def outline_prompt(structure_json: str) -> list[dict]:
    """Prompt for Stage 4: generate 60-chapter outline."""
    return [
        {
            "role": "system",
            "content": (
                "你是一位专业的小说编辑。你的任务是基于全书结构，规划一个60章的改写大纲。"
                "每章目标约1100字，总计约66000字。"
                "改写是真正的重写，不是简单缩减。要保持剧情完整、人物弧线清晰。"
                "前期铺设可以压缩较多章节，高潮和转折处要保留更多细节。"
                "请严格以 JSON 格式输出。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"以下是全书结构分析：\n\n{structure_json}\n\n"
                "请生成60章的改写大纲，以 JSON 格式输出：\n"
                '{"chapters": [\n'
                "  {\n"
                '    "chapter": 1,\n'
                '    "title": "章节标题",\n'
                '    "target_words": 1100,\n'
                '    "source_chapters": [0, 1, 2],\n'
                '    "plot_points": ["要覆盖的剧情点"],\n'
                '    "characters_involved": ["角色名"],\n'
                '    "tone": "章节基调"\n'
                "  },\n"
                "  ...\n"
                "]}"
            ),
        },
    ]


def rewrite_chapter_prompt(
    outline_chapter: OutlineChapter,
    source_text: str,
    book_settings: str,
    rolling_summary: RollingSummary | None,
    writing_style: str,
) -> list[dict]:
    """Prompt for Stage 5: rewrite a single chapter."""
    summary_section = ""
    if rolling_summary:
        recent_text = "\n".join(
            f"第{e.chapter}章：{e.summary}" for e in rolling_summary.recent
        )
        summary_section = (
            f"【前文压缩摘要】\n{rolling_summary.compressed}\n\n"
            f"【最近章节摘要】\n{recent_text}\n\n"
        )

    return [
        {
            "role": "system",
            "content": (
                "你是一位专业的小说作家。你的任务是基于原文和大纲，重新创作一个章节。\n"
                "要求：\n"
                "1. 这是重写，不是删减或微调。用你自己的语言重新叙述故事。\n"
                f"2. 字数要求：约{outline_chapter.target_words}字（允许±10%偏差）。\n"
                f"3. 保持原文的写作风格：{writing_style}\n"
                "4. 保持人物性格和说话方式的一致性。\n"
                "5. 直接输出章节正文，不要包含章节标题，不要输出任何解释。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"【全书设定】\n{book_settings}\n\n"
                f"{summary_section}"
                f"【本章大纲】\n"
                f"标题：{outline_chapter.title}\n"
                f"要覆盖的剧情点：{', '.join(outline_chapter.plot_points)}\n"
                f"涉及角色：{', '.join(outline_chapter.characters_involved)}\n"
                f"基调：{outline_chapter.tone}\n\n"
                f"【对应的原文内容】\n{source_text}\n\n"
                f"请基于以上信息，重写本章（约{outline_chapter.target_words}字）："
            ),
        },
    ]


def chapter_summary_prompt(chapter_text: str, chapter_number: int) -> list[dict]:
    """Prompt to generate a brief summary of a rewritten chapter for rolling context."""
    return [
        {
            "role": "system",
            "content": "请用100-200字概括以下章节的主要内容。直接输出摘要，不要任何前缀或解释。",
        },
        {
            "role": "user",
            "content": f"第{chapter_number}章：\n\n{chapter_text}",
        },
    ]


def compress_summaries_prompt(summaries: list[dict]) -> list[dict]:
    """Prompt to compress older chapter summaries into a condensed paragraph."""
    text = "\n".join(f"第{s['chapter']}章：{s['summary']}" for s in summaries)
    return [
        {
            "role": "system",
            "content": "请将以下多个章节摘要压缩为一段500字以内的综合概述。保留关键剧情和人物发展。直接输出，不要前缀。",
        },
        {
            "role": "user",
            "content": text,
        },
    ]
