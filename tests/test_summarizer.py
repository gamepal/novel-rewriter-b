import json
import pytest

from src.summarizer import create_chunk_summaries, synthesize_book_structure
from src.models import RawChapter, ChunkSummary, BookStructure


def _make_chapters(n: int) -> list[RawChapter]:
    return [
        RawChapter(index=i, title=f"第{i+1}章", content=f"章节{i+1}的内容" * 20, char_count=200)
        for i in range(n)
    ]


def _chunk_summary_json(chunk_index: int, covered: list[int]) -> str:
    return json.dumps({
        "plot_events": [f"事件{chunk_index}"],
        "characters": [{"name": "张三", "role": "主角", "first_appear": chunk_index == 0, "actions": "行动"}],
        "world_settings": [f"设定{chunk_index}"],
        "foreshadowing": [],
        "emotional_arc": "平稳",
        "summary": f"第{chunk_index}块摘要",
    }, ensure_ascii=False)


def _book_structure_json() -> str:
    return json.dumps({
        "main_plot": "主线剧情",
        "sub_plots": ["支线1"],
        "character_profiles": [{"name": "张三", "description": "主角", "arc": "成长"}],
        "world_building": ["设定1"],
        "key_turning_points": [{"chapter_range": "1-5", "event": "转折", "impact": "重大"}],
        "writing_style": "朴实",
    }, ensure_ascii=False)


@pytest.mark.asyncio
async def test_create_chunk_summaries(mock_llm):
    chapters = _make_chapters(10)
    chunks = [[0, 1, 2, 3, 4], [3, 4, 5, 6, 7], [6, 7, 8, 9]]
    mock_llm.set_responses([
        _chunk_summary_json(0, chunks[0]),
        _chunk_summary_json(1, chunks[1]),
        _chunk_summary_json(2, chunks[2]),
    ])
    summaries = await create_chunk_summaries(mock_llm, chapters, chunks)
    assert len(summaries) == 3
    assert isinstance(summaries[0], ChunkSummary)
    assert summaries[0].chunk_index == 0
    assert len(mock_llm.calls) == 3


@pytest.mark.asyncio
async def test_synthesize_book_structure(mock_llm):
    summaries = [
        ChunkSummary(
            chunk_index=0, covered_chapters=[0, 1],
            plot_events=["事件1"], characters=[], world_settings=[],
            foreshadowing=[], emotional_arc="平稳", summary="摘要",
        )
    ]
    mock_llm.set_responses([_book_structure_json()])
    structure = await synthesize_book_structure(mock_llm, summaries, max_tokens=100000)
    assert isinstance(structure, BookStructure)
    assert structure.main_plot == "主线剧情"
