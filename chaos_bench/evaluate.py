from __future__ import annotations

import re
from collections.abc import Sequence


def page_recall(text: str, changes: Sequence[dict]) -> tuple[float, list[bool]]:
    if not isinstance(text, str) or not changes:
        raise ValueError("A page requires text and at least one annotated change.")
    words = []
    for change in changes:
        word = change.get("ocr_ans")
        if not isinstance(word, str) or not word:
            raise ValueError("Each change requires a nonempty ocr_ans.")
        if word not in words:
            words.append(word)
    hits = [
        bool(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text, re.IGNORECASE))
        for word in words
    ]
    return sum(hits) / len(hits), hits


def summarize(results: list[dict]) -> dict:
    if not results:
        raise ValueError("At least one page is required.")
    scored = [row for row in results if row["status"] == "scored"]
    return {
        "pages": len(results),
        "scored": len(scored),
        "failed": len(results) - len(scored),
        "pageRecall": sum(row["recall"] for row in scored) / len(results) if len(scored) == len(results) else None,
    }
