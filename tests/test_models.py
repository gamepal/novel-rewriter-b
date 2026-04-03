from src.models import (
    RawChapter, ParseResult, ChunkSummary, BookStructure,
    OutlineChapter, Outline, ProjectStage, ProviderConfig, ProviderType,
)


def test_raw_chapter_creation():
    ch = RawChapter(index=0, title="第一章 测试", content="内容", char_count=2)
    assert ch.index == 0
    assert ch.char_count == 2


def test_parse_result():
    ch = RawChapter(index=0, title="第一章", content="x" * 100, char_count=100)
    result = ParseResult(total_chars=100, chapters=[ch])
    assert len(result.chapters) == 1


def test_project_stage_enum():
    assert ProjectStage.CREATED == "created"
    assert ProjectStage.REWRITING == "rewriting"


def test_provider_config():
    cfg = ProviderConfig(
        name="OpenAI",
        provider_type=ProviderType.OPENAI_COMPAT,
        api_key="sk-test",
        model="gpt-4o",
    )
    assert cfg.base_url == ""
    assert cfg.max_context_tokens == 128000


def test_outline_chapter():
    ch = OutlineChapter(
        chapter=1, title="开端", target_words=1100,
        source_chapters=[0, 1, 2], plot_points=["事件1"],
        characters_involved=["张三"], tone="平稳",
    )
    assert ch.chapter == 1
    assert len(ch.source_chapters) == 3
