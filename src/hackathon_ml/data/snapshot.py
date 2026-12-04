"""Shared source identity and standard-library snapshot helpers."""
from __future__ import annotations

import json
from pathlib import Path

DATASET = "twangodev/devpost-hacks"
REVISION = "3cb29f15841c7b61fd78a20ff12127e0846dc227"
EXPECTED_SOURCE_ROWS = 2222
UNPUBLISHED_EVENTS = frozenset({"hacktech-by-caltech-2026"})


def read_jsonl(path: Path, expected_rows: int = EXPECTED_SOURCE_ROWS) -> list[dict]:
    """Split physical newlines only: source text can contain U+2028/U+2029."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    if len(rows) != expected_rows:
        raise RuntimeError(f"Pinned cache has {len(rows)} rows; expected {expected_rows}")
    return rows


def known_outcome(row: dict) -> str | None:
    """Unknown publication status or missing outcome must never become class 0."""
    if row.get("hackathon") in UNPUBLISHED_EVENTS or not str(row.get("results") or "").strip():
        return None
    if row.get("is_winner") is True:
        return "winner"
    if row.get("is_winner") is False:
        return "non_winner"
    return None
