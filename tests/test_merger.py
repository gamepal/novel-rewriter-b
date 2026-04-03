from pathlib import Path
from src.merger import merge_chapters
from src.models import OutlineChapter


def _make_outline_chapters(n: int) -> list[OutlineChapter]:
    return [
        OutlineChapter(
            chapter=i + 1, title=f"第{i+1}章 标题{i+1}", target_words=1100,
            source_chapters=[], plot_points=[], characters_involved=[], tone="",
        )
        for i in range(n)
    ]


def test_merge_chapters(tmp_path):
    rewritten_dir = tmp_path / "rewritten"
    rewritten_dir.mkdir()
    outline = _make_outline_chapters(3)
    for i in range(3):
        (rewritten_dir / f"chapter_{i+1:02d}.txt").write_text(f"第{i+1}章正文内容" * 50, encoding="utf-8")

    output_path = tmp_path / "output.txt"
    merge_chapters(outline, rewritten_dir, output_path)

    text = output_path.read_text(encoding="utf-8")
    assert "第1章 标题1" in text
    assert "第2章 标题2" in text
    assert "第3章 标题3" in text
    assert "第1章正文内容" in text


def test_merge_skips_missing(tmp_path):
    rewritten_dir = tmp_path / "rewritten"
    rewritten_dir.mkdir()
    outline = _make_outline_chapters(3)
    (rewritten_dir / "chapter_01.txt").write_text("内容1", encoding="utf-8")
    (rewritten_dir / "chapter_03.txt").write_text("内容3", encoding="utf-8")

    output_path = tmp_path / "output.txt"
    merge_chapters(outline, rewritten_dir, output_path)

    text = output_path.read_text(encoding="utf-8")
    assert "内容1" in text
    assert "内容3" in text
    assert "第2章 标题2" in text
