import json
import pytest
import pytest_asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.pipeline import Pipeline
from src.database import Database
from src.models import ProjectStage, ProviderType


def _chunk_summary_json() -> str:
    return json.dumps({
        "plot_events": ["事件1"],
        "characters": [{"name": "主角", "role": "主角", "first_appear": True, "actions": "冒险"}],
        "world_settings": ["设定1"],
        "foreshadowing": [],
        "emotional_arc": "平稳",
        "summary": "摘要",
    }, ensure_ascii=False)


def _structure_json() -> str:
    return json.dumps({
        "main_plot": "主线", "sub_plots": ["支线"],
        "character_profiles": [{"name": "主角", "description": "主角", "arc": "成长"}],
        "world_building": ["设定"], "key_turning_points": [],
        "writing_style": "朴实",
    }, ensure_ascii=False)


@pytest.fixture
def sample_novel(tmp_path):
    """Create a small 10-chapter novel."""
    parts = [f"第{i}章 标题{i}\n\n{'内容' * 100}\n\n" for i in range(1, 11)]
    path = tmp_path / "novel.txt"
    path.write_text("".join(parts), encoding="utf-8")
    return path


@pytest_asyncio.fixture
async def pipeline_setup(tmp_path, sample_novel, mock_llm):
    db = Database(tmp_path / "test.db")
    await db.init()
    data_dir = tmp_path / "data" / "projects"
    data_dir.mkdir(parents=True)
    pipeline = Pipeline(db=db, data_dir=data_dir)
    project_id = await db.create_project("测试", str(sample_novel))
    yield pipeline, project_id, mock_llm, db
    await db.close()


@pytest.mark.asyncio
async def test_pipeline_stage1_parsing(pipeline_setup):
    pipeline, project_id, mock_llm, db = pipeline_setup
    await pipeline.run_stage1_parse(project_id)
    project = await db.get_project(project_id)
    assert project["stage"] == ProjectStage.PARSING.value
    project_dir = pipeline._project_dir(project_id)
    assert (project_dir / "chapters_raw.json").exists()


@pytest.mark.asyncio
async def test_pipeline_creates_project_dir(pipeline_setup):
    pipeline, project_id, mock_llm, db = pipeline_setup
    await pipeline.run_stage1_parse(project_id)
    project_dir = pipeline._project_dir(project_id)
    assert project_dir.exists()


@pytest.mark.asyncio
async def test_full_pipeline_small_novel(pipeline_setup):
    """Integration test: run all 6 stages on a small novel."""
    pipeline, project_id, mock_llm, db = pipeline_setup

    chunk_summary = json.dumps({
        "plot_events": ["事件1"],
        "characters": [{"name": "主角", "role": "主角", "first_appear": True, "actions": "冒险"}],
        "world_settings": ["设定1"],
        "foreshadowing": [],
        "emotional_arc": "平稳",
        "summary": "摘要",
    }, ensure_ascii=False)

    structure = json.dumps({
        "main_plot": "主线", "sub_plots": ["支线"],
        "character_profiles": [{"name": "主角", "description": "主角", "arc": "成长"}],
        "world_building": ["设定"], "key_turning_points": [],
        "writing_style": "朴实",
    }, ensure_ascii=False)

    outline = json.dumps({
        "chapters": [
            {
                "chapter": i + 1,
                "title": f"第{i+1}章 标题",
                "target_words": 1100,
                "source_chapters": [i * 3, i * 3 + 1, i * 3 + 2] if i * 3 + 2 < 10 else [9],
                "plot_points": [f"事件{i+1}"],
                "characters_involved": ["主角"],
                "tone": "平稳",
            }
            for i in range(3)
        ]
    }, ensure_ascii=False)

    chapter_responses = []
    for i in range(3):
        chapter_responses.append("重写的章节内容。" * 122)  # rewrite (~1098 chars, within 20% of 1100)
        chapter_responses.append(f"第{i+1}章摘要。")       # summary

    all_responses = [
        chunk_summary,   # stage 2: 1 chunk
        structure,       # stage 3
        outline,         # stage 4
    ] + chapter_responses  # stage 5

    mock_llm.set_responses(all_responses)

    await pipeline.run_stage1_parse(project_id)
    await pipeline.run_stage2_summarize(project_id, mock_llm, 100000)
    await pipeline.run_stage3_synthesize(project_id, mock_llm, 100000)
    await pipeline.run_stage4_outline(project_id, mock_llm)
    await pipeline.run_stage5_rewrite(project_id, mock_llm)
    await pipeline.run_stage6_merge(project_id)

    # Verify final output
    project_dir = pipeline._project_dir(project_id)
    output = (project_dir / "output.txt").read_text(encoding="utf-8")
    assert "重写的章节内容" in output
    assert "第1章" in output

    # Verify DB state
    project = await db.get_project(project_id)
    assert project["stage"] == "completed"
    assert project["rewritten_chapters"] == 3
