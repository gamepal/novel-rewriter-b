import json
import pytest

from src.outline_planner import generate_outline
from src.models import BookStructure, CharacterProfile, TurningPoint, Outline


@pytest.fixture
def sample_structure():
    return BookStructure(
        main_plot="主角从普通人成长为英雄",
        sub_plots=["爱情线", "师徒线"],
        character_profiles=[
            CharacterProfile(name="张三", description="主角", arc="从懦弱到勇敢"),
        ],
        world_building=["修仙世界"],
        key_turning_points=[
            TurningPoint(chapter_range="1-10", event="入门", impact="开启修仙之路"),
        ],
        writing_style="朴实有力",
    )


@pytest.mark.asyncio
async def test_generate_outline(mock_llm, sample_structure):
    outline_data = {
        "chapters": [
            {
                "chapter": i + 1,
                "title": f"第{i+1}章标题",
                "target_words": 1100,
                "source_chapters": [i * 3, i * 3 + 1, i * 3 + 2],
                "plot_points": [f"剧情点{i+1}"],
                "characters_involved": ["张三"],
                "tone": "平稳",
            }
            for i in range(60)
        ]
    }
    mock_llm.set_responses([json.dumps(outline_data, ensure_ascii=False)])
    outline = await generate_outline(mock_llm, sample_structure)
    assert isinstance(outline, Outline)
    assert len(outline.chapters) == 60
    assert outline.chapters[0].chapter == 1
    assert outline.chapters[59].chapter == 60
