from __future__ import annotations

import logging
from pathlib import Path

from src.models import OutlineChapter

logger = logging.getLogger(__name__)


def merge_chapters(
    outline: list[OutlineChapter],
    rewritten_dir: Path,
    output_path: Path,
) -> None:
    parts: list[str] = []

    for ch in outline:
        file_path = rewritten_dir / f"chapter_{ch.chapter:02d}.txt"
        title_line = f"{ch.title}\n"

        if file_path.exists():
            content = file_path.read_text(encoding="utf-8").strip()
            parts.append(f"{title_line}\n{content}")
        else:
            logger.warning(f"Missing rewritten file: {file_path}")
            parts.append(f"{title_line}\n[本章内容缺失]")

    output_path.write_text("\n\n\n".join(parts), encoding="utf-8")
    logger.info(f"Merged {len(outline)} chapters to {output_path}")
