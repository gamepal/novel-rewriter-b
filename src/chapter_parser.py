from __future__ import annotations

import re
from src.models import RawChapter, ParseResult

# Chinese numeral mapping for detection
_CN_NUMS = "一二三四五六七八九十百千零〇两"

# Patterns ordered by priority — each returns (regex, format_name)
_PATTERNS = [
    # 第X章 (Chinese numerals)
    (re.compile(rf"^第[{_CN_NUMS}]+章\s*.*$", re.MULTILINE), "di_cn_zhang"),
    # 第X章 (Arabic numerals)
    (re.compile(r"^第\d+章\s*.*$", re.MULTILINE), "di_ar_zhang"),
    # 第X章 (Full-width numerals)
    (re.compile(r"^第[０-９]+章\s*.*$", re.MULTILINE), "di_fw_zhang"),
    # 第X回
    (re.compile(rf"^第[{_CN_NUMS}\d０-９]+回\s*.*$", re.MULTILINE), "di_hui"),
    # 第X节
    (re.compile(rf"^第[{_CN_NUMS}\d０-９]+节\s*.*$", re.MULTILINE), "di_jie"),
    # Chapter X
    (re.compile(r"^[Cc][Hh][Aa][Pp][Tt][Ee][Rr]\s+\d+\s*.*$", re.MULTILINE), "chapter_en"),
    # Bare number on its own line
    (re.compile(r"^\d{1,4}[\.、]?\s*$", re.MULTILINE), "bare_number"),
]


def _detect_best_pattern(text: str) -> re.Pattern | None:
    """Find the chapter heading pattern that appears most frequently."""
    best_pattern = None
    best_count = 0
    for pattern, _name in _PATTERNS:
        matches = pattern.findall(text)
        if len(matches) > best_count:
            best_count = len(matches)
            best_pattern = pattern
    if best_count < 1:
        return None
    return best_pattern


def parse_chapters(text: str) -> ParseResult:
    """Parse a novel text into chapters using smart heading detection."""
    if not text.strip():
        return ParseResult(total_chars=0, chapters=[])

    pattern = _detect_best_pattern(text)
    if pattern is None:
        # No recognizable chapter pattern — treat entire text as one chapter
        content = text.strip()
        if not content:
            return ParseResult(total_chars=0, chapters=[])
        ch = RawChapter(index=0, title="全文", content=content, char_count=len(content))
        return ParseResult(total_chars=len(content), chapters=[ch])

    # Find all heading positions
    matches = list(pattern.finditer(text))

    chapters: list[RawChapter] = []
    idx = 0

    # Handle preamble (content before first heading)
    first_start = matches[0].start()
    preamble = text[:first_start].strip()
    if preamble:
        chapters.append(RawChapter(
            index=idx, title="序章", content=preamble, char_count=len(preamble),
        ))
        idx += 1

    # Split by headings
    for i, match in enumerate(matches):
        title = match.group(0).strip()
        content_start = match.end()
        content_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[content_start:content_end].strip()
        chapters.append(RawChapter(
            index=idx, title=title, content=content, char_count=len(content),
        ))
        idx += 1

    total = sum(ch.char_count for ch in chapters)
    return ParseResult(total_chars=total, chapters=chapters)
