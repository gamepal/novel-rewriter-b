from __future__ import annotations

from src.models import RawChapter

_TOKENS_PER_CHAR = 1.5


def _estimate_tokens(text: str) -> int:
    return int(len(text) * _TOKENS_PER_CHAR)


def chunk_chapters(
    chapters: list[RawChapter],
    max_tokens_per_chunk: int,
    overlap: int = 2,
) -> list[list[int]]:
    if not chapters:
        return []

    chunks: list[list[int]] = []
    current_chunk: list[int] = []
    current_tokens = 0

    i = 0
    while i < len(chapters):
        ch = chapters[i]
        ch_tokens = _estimate_tokens(ch.content)

        if current_chunk and current_tokens + ch_tokens > max_tokens_per_chunk:
            chunks.append(current_chunk)
            overlap_start = max(0, len(current_chunk) - overlap)
            overlap_indices = current_chunk[overlap_start:]
            current_chunk = list(overlap_indices)
            current_tokens = sum(
                _estimate_tokens(chapters[idx].content) for idx in current_chunk
            )
            continue

        current_chunk.append(ch.index)
        current_tokens += ch_tokens
        i += 1

    if current_chunk:
        chunks.append(current_chunk)

    return chunks
