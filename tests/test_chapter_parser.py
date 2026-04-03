from src.chapter_parser import parse_chapters
from src.models import ParseResult


def test_parse_di_x_zhang_format():
    """Test '第X章' format with Chinese numerals."""
    text = (
        "第一章 初入江湖\n\n这是第一章内容。\n\n"
        "第二章 风云际会\n\n这是第二章内容。\n\n"
        "第三章 暗流涌动\n\n这是第三章内容。\n"
    )
    result = parse_chapters(text)
    assert isinstance(result, ParseResult)
    assert len(result.chapters) == 3
    assert result.chapters[0].title == "第一章 初入江湖"
    assert "第一章内容" in result.chapters[0].content


def test_parse_arabic_number_format():
    """Test '第1章' format with Arabic numerals."""
    text = (
        "第1章 开始\n\n内容一。\n\n"
        "第2章 发展\n\n内容二。\n\n"
    )
    result = parse_chapters(text)
    assert len(result.chapters) == 2
    assert result.chapters[1].title == "第2章 发展"


def test_parse_chapter_english_format():
    """Test 'Chapter X' format."""
    text = (
        "Chapter 1 The Beginning\n\nContent one.\n\n"
        "Chapter 2 The Journey\n\nContent two.\n\n"
    )
    result = parse_chapters(text)
    assert len(result.chapters) == 2


def test_parse_di_x_hui_format():
    """Test '第X回' format."""
    text = (
        "第一回 起始\n\n内容一。\n\n"
        "第二回 转折\n\n内容二。\n\n"
    )
    result = parse_chapters(text)
    assert len(result.chapters) == 2


def test_parse_preamble_becomes_prologue():
    """Content before first chapter marker becomes prologue."""
    text = (
        "这是引言部分的内容。\n\n"
        "第一章 正文开始\n\n这是正文。\n"
    )
    result = parse_chapters(text)
    assert len(result.chapters) == 2
    assert result.chapters[0].title == "序章"
    assert "引言" in result.chapters[0].content


def test_parse_fullwidth_numbers():
    """Test full-width number format like '第１章'."""
    text = (
        "第１章 标题一\n\n内容一。\n\n"
        "第２章 标题二\n\n内容二。\n\n"
    )
    result = parse_chapters(text)
    assert len(result.chapters) == 2


def test_parse_char_count():
    """Each chapter has correct char_count."""
    text = "第一章 测试\n\n" + "字" * 100 + "\n\n" + "第二章 测试二\n\n" + "字" * 200 + "\n"
    result = parse_chapters(text)
    assert result.chapters[0].char_count == 100
    assert result.chapters[1].char_count == 200
    assert result.total_chars == 300


def test_parse_mixed_format_picks_most_common():
    """When multiple formats exist, pick the most common one."""
    parts = []
    for i in range(1, 21):
        parts.append(f"第{i}章 章节{i}\n\n内容{i}。\n\n")
    # Add a stray 'Chapter' heading — should be ignored as minority format
    parts.insert(5, "Chapter 99 Stray\n\nStray content.\n\n")
    text = "".join(parts)
    result = parse_chapters(text)
    assert len(result.chapters) == 20


def test_parse_empty_text():
    """Empty text returns empty result."""
    result = parse_chapters("")
    assert len(result.chapters) == 0
    assert result.total_chars == 0
