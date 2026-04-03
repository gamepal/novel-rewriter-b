from src.chunker import chunk_chapters
from src.models import RawChapter


def _make_chapters(n: int, chars_each: int = 500) -> list[RawChapter]:
    return [
        RawChapter(index=i, title=f"第{i+1}章", content="字" * chars_each, char_count=chars_each)
        for i in range(n)
    ]


def test_single_chunk_when_small():
    chapters = _make_chapters(5, chars_each=100)
    chunks = chunk_chapters(chapters, max_tokens_per_chunk=5000)
    assert len(chunks) == 1
    assert chunks[0] == list(range(5))


def test_multiple_chunks():
    chapters = _make_chapters(20, chars_each=1000)
    chunks = chunk_chapters(chapters, max_tokens_per_chunk=5000)
    assert len(chunks) > 1
    all_indices = set()
    for chunk in chunks:
        all_indices.update(chunk)
    assert all_indices == set(range(20))


def test_overlap_between_chunks():
    chapters = _make_chapters(20, chars_each=1000)
    chunks = chunk_chapters(chapters, max_tokens_per_chunk=5000, overlap=2)
    for i in range(1, len(chunks)):
        prev_tail = set(chunks[i - 1][-2:])
        curr_head = set(chunks[i][:2])
        assert len(prev_tail & curr_head) > 0, f"No overlap between chunk {i-1} and {i}"


def test_empty_chapters():
    chunks = chunk_chapters([], max_tokens_per_chunk=5000)
    assert chunks == []


def test_single_huge_chapter():
    chapters = _make_chapters(1, chars_each=100000)
    chunks = chunk_chapters(chapters, max_tokens_per_chunk=5000)
    assert len(chunks) == 1
    assert chunks[0] == [0]
