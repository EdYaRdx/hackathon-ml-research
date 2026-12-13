"""Источник данных, чтение JSONL и правила определения исхода."""
from __future__ import annotations

import json
from pathlib import Path

DATASET = "twangodev/devpost-hacks"
REVISION = "3cb29f15841c7b61fd78a20ff12127e0846dc227"
EXPECTED_SOURCE_ROWS = 2222
UNPUBLISHED_EVENTS = frozenset({"hacktech-by-caltech-2026"})


def read_jsonl(path: Path, expected_rows: int = EXPECTED_SOURCE_ROWS) -> list[dict]:
    """Читает записи JSONL в список словарей и проверяет их количество."""
    # U+2028/U+2029 встречаются внутри текстов, поэтому splitlines здесь не подходит.
    # Файл читается целиком: память O(B), где B — размер JSONL.
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    if len(rows) != expected_rows:
        raise RuntimeError(f"Pinned cache has {len(rows)} rows; expected {expected_rows}")
    return rows


def known_outcome(row: dict) -> str | None:
    """Возвращает winner, non_winner или None, если результат неизвестен."""
    # Заполненный is_winner не подтверждает, что итоги события уже опубликованы.
    if row.get("hackathon") in UNPUBLISHED_EVENTS or not str(row.get("results") or "").strip():
        return None
    # Проверяем именно bool: числа 0/1 и строки не принимаются за достоверные метки.
    if row.get("is_winner") is True:
        return "winner"
    if row.get("is_winner") is False:
        return "non_winner"
    return None


def readme_repos(row: dict) -> set[str]:
    """Возвращает идентификаторы репозиториев, для которых в записи есть непустой README."""
    repos = set()
    for entry in row.get("readmes") or []:
        entry = entry or {}
        repo = str(entry.get("repo") or "").strip().lower()
        content = entry.get("content")
        if repo and isinstance(content, str) and content.strip():
            repos.add(repo)
    return repos
