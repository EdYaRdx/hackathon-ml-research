"""Подготовка локальной выборки для технологического baseline."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from hackathon_ml.data.snapshot import UNPUBLISHED_EVENTS, known_outcome, read_jsonl
from hackathon_ml.features.technology import normalize_and_screen_tags

EXPECTED_ROWS = 2161
EXPECTED_WINNERS = 363


def load_data(pinned_jsonl: Path, analytical_csv: Path) -> tuple[pd.DataFrame, dict]:
    """Возвращает проверенную таблицу с метками и тегами, а также число исходных строк."""
    if not pinned_jsonl.is_file():
        raise FileNotFoundError(f"Pinned cache not found: {pinned_jsonl}; run the Data Audit first")
    if not analytical_csv.is_file():
        raise FileNotFoundError(f"Prepared analytical table not found: {analytical_csv}; run Data Quality EDA first")

    source_records = read_jsonl(pinned_jsonl)
    source_ids = [str(row.get("project_id") or "") for row in source_records]
    if any(not project_id for project_id in source_ids) or len(source_ids) != len(set(source_ids)):
        raise RuntimeError("Pinned cache must have unique, non-empty project_id values")

    analytical = pd.read_csv(analytical_csv, dtype={"project_id": "string"})
    if len(analytical) != EXPECTED_ROWS:
        raise RuntimeError(f"Prepared table has {len(analytical)} rows; expected {EXPECTED_ROWS}")
    if analytical["project_id"].isna().any() or analytical["project_id"].duplicated().any():
        raise RuntimeError("Prepared table must have one non-empty row per project_id")
    if UNPUBLISHED_EVENTS.intersection(analytical["hackathon"].astype(str)):
        raise RuntimeError("Unpublished HackTech 2026 must not enter the labeled table")

    # Число строк само по себе не обнаружит подмену одного проекта другим.
    expected_ids = {str(row["project_id"]) for row in source_records
                    if row.get("hackathon") not in UNPUBLISHED_EVENTS}
    if set(analytical["project_id"].astype(str)) != expected_ids:
        raise RuntimeError("Analytical project IDs must exactly match the eligible source IDs")

    # Совпадение ID и числа победителей не обнаружит перестановку меток или событий.
    # Индекс по ID позволяет сверить каждую строку за O(S+A), а не искать её перебором:
    # S — число исходных записей, A — число строк аналитической таблицы.
    source_by_id = {str(row["project_id"]): row for row in source_records}
    for row in analytical.itertuples(index=False):
        source_row = source_by_id[str(row.project_id)]
        if (pd.isna(row.hackathon) or pd.isna(row.outcome)
                or row.hackathon != source_row.get("hackathon")
                or row.outcome != known_outcome(source_row)):
            raise RuntimeError("Analytical hackathon/outcome must match the source for every project_id")

    # Из источника берём только ключ и технологии, исключая тексты и результаты.
    source_features = pd.DataFrame([
        {"project_id": str(row.get("project_id") or ""), "built_with": row.get("built_with")}
        for row in source_records
    ])
    # one_to_one защищает от размножения строк при соединении таблиц.
    data = analytical.merge(source_features, on="project_id", how="left", validate="one_to_one")
    if data["built_with"].isna().all():
        raise RuntimeError("No built_with values joined to the analytical projects")

    known_outcomes = data["outcome"].map({"winner": 1, "non_winner": 0})
    if known_outcomes.isna().any():
        raise RuntimeError("Analytical table contains an unexpected outcome value")
    # int8 достаточно для 0/1; неизвестные метки проверены до преобразования.
    data["is_winner"] = known_outcomes.astype("int8")
    if int(data["is_winner"].sum()) != EXPECTED_WINNERS:
        raise RuntimeError(f"Expected {EXPECTED_WINNERS} winners; got {int(data['is_winner'].sum())}")
    if set(data["is_winner"].unique()) != {0, 1}:
        raise RuntimeError("The labeled dataset must contain both classes")

    tag_rows = [normalize_and_screen_tags(value) for value in data["built_with"]]
    data["technology_tags"] = [item[0] for item in tag_rows]
    data["outcome_like_tags"] = [item[1] for item in tag_rows]
    data["non_string_tag_entries"] = [item[2] for item in tag_rows]
    data["punctuation_only_tag_entries"] = [item[3] for item in tag_rows]
    data["technology_count"] = data["technology_tags"].map(len).astype("int32")

    if len(data) != EXPECTED_ROWS or data["project_id"].nunique() != EXPECTED_ROWS:
        raise RuntimeError("The joined experiment table is not one row per prepared project")
    return data, {"source_rows": len(source_records), "project_rows": len(data)}
