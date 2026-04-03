import json
import pytest

from src.rewriter import rewrite_chapter, generate_chapter_summary, update_rolling_summary
from src.models import (
    OutlineChapter, RawChapter, BookStructure, CharacterProfile,
    TurningPoint, RollingSummary, ChapterSummaryEntry,
)


@pytest.fixture
def sample_outline_chapter():
    return OutlineChapter(
        chapter=1, title="开端", target_words=1100,
        source_chapters=[0, 1, 2],
        plot_points=["主角登场", "初遇导师"],
        characters_involved=["张三", "李四"],
        tone="平稳叙事",
    )


@pytest.fixture
def sample_raw_chapters():
    return [
        RawChapter(index=0, title="第1章", content="原文内容0" * 50, char_count=250),
        RawChapter(index=1, title="第2章", content="原文内容1" * 50, char_count=250),
        RawChapter(index=2, title="第3章", content="原文内容2" * 50, char_count=250),
    ]


@pytest.fixture
def sample_structure():
    return BookStructure(
        main_plot="成长故事", sub_plots=["支线"],
        character_profiles=[CharacterProfile(name="张三", description="主角", arc="成长")],
        world_building=["修仙世界"],
        key_turning_points=[TurningPoint(chapter_range="1-5", event="入门", impact="开始")],
        writing_style="朴实",
    )


@pytest.mark.asyncio
async def test_rewrite_chapter(mock_llm, sample_outline_chapter, sample_raw_chapters, sample_structure):
    rewritten_text = "重写后的章节内容。" * 122  # ~1098 chars, within 20% of 1100
    mock_llm.set_responses([rewritten_text])
    result = await rewrite_chapter(
        mock_llm, sample_outline_chapter, sample_raw_chapters, sample_structure, None,
    )
    assert len(result) > 0
    assert "重写后" in result


@pytest.mark.asyncio
async def test_rewrite_chapter_retries_on_bad_word_count(mock_llm, sample_outline_chapter, sample_raw_chapters, sample_structure):
    """If first attempt is too short, retries once."""
    short_text = "太短了。"
    good_text = "重写后的章节内容。" * 55
    mock_llm.set_responses([short_text, good_text])
    result = await rewrite_chapter(
        mock_llm, sample_outline_chapter, sample_raw_chapters, sample_structure, None,
    )
    assert len(mock_llm.calls) == 2  # Called twice due to retry
    assert "重写后" in result


@pytest.mark.asyncio
async def test_generate_chapter_summary(mock_llm):
    mock_llm.set_responses(["这是第一章的摘要内容。"])
    summary = await generate_chapter_summary(mock_llm, "章节正文内容", 1)
    assert "摘要" in summary


def test_update_rolling_summary_under_limit():
    current = RollingSummary(recent=[], compressed="")
    new_entry = ChapterSummaryEntry(chapter=1, summary="第一章摘要")
    updated = update_rolling_summary(current, new_entry, compress_threshold=5)
    assert len(updated.recent) == 1


def test_update_rolling_summary_triggers_compression():
    entries = [ChapterSummaryEntry(chapter=i, summary=f"第{i}章摘要") for i in range(1, 6)]
    current = RollingSummary(recent=entries, compressed="")
    new_entry = ChapterSummaryEntry(chapter=6, summary="第6章摘要")
    updated = update_rolling_summary(current, new_entry, compress_threshold=5)
    assert len(updated.recent) == 5
    assert updated.recent[0].chapter == 2
    assert "第1章摘要" in updated.compressed
