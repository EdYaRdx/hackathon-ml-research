"""Проверки ключевой логики на небольших синтетических данных без сети."""

import json
from functools import partial

import numpy as np
import pandas as pd
import pytest

from hackathon_ml.data import baseline
from hackathon_ml.data.snapshot import known_outcome, read_jsonl
from hackathon_ml.evaluation.metrics import classification_metrics
from hackathon_ml.evaluation.splits import split_event
from hackathon_ml.features.technology import encode_technology_fold, normalize_and_screen_tags


def test_normalization_deduplicates_and_screens_outcome_words():
    tags, suspicious, non_string, punctuation = normalize_and_screen_tags(
        [" Python ", "PYTHON", "C++", "  ", "!!!", None, 42, "First-place", "award", "awardify"]
    )
    assert tags == ("awardify", "c++", "python")
    assert suspicious == ("award", "first-place")
    assert (non_string, punctuation) == (2, 1)
    assert normalize_and_screen_tags(None) == ((), (), 0, 0)


@pytest.mark.parametrize(
    "changes",
    [
        {"hackathon": "hacktech-by-caltech-2026"},
        {"results": None},
        {"results": "  "},
        {"is_winner": None},
        {"is_winner": 0},
    ],
)
def test_unknown_outcome_is_not_a_negative_label(changes):
    row = {"hackathon": "event-a", "results": "submitted", "is_winner": False}
    assert known_outcome(row) == "non_winner"
    assert known_outcome({**row, "is_winner": True}) == "winner"
    assert known_outcome({**row, **changes}) is None


def test_jsonl_keeps_unicode_line_separators_inside_records(tmp_path):
    source = tmp_path / "sample.jsonl"
    rows = [{"text": "one\u2028two\u2029three"}, {"text": "four"}]
    source.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    assert read_jsonl(source, expected_rows=2) == rows
    with pytest.raises(RuntimeError, match="expected 3"):
        read_jsonl(source, expected_rows=3)


@pytest.mark.parametrize("column", ["project_id", "outcome", "hackathon"])
def test_baseline_loader_rejects_source_mismatches(tmp_path, monkeypatch, column):
    # Подмены сохраняют число строк и победителей, а перестановка событий — их состав.
    source = tmp_path / "sample.jsonl"
    records = [
        {
            "project_id": "p0",
            "hackathon": "a",
            "built_with": ["Python"],
            "results": "prize",
            "is_winner": True,
        },
        {"project_id": "p1", "hackathon": "b", "built_with": [], "results": "submitted", "is_winner": False},
        {"project_id": "p2", "hackathon": "hacktech-by-caltech-2026", "built_with": []},
    ]
    source.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
    table = pd.DataFrame(
        {"project_id": ["p0", "p1"], "hackathon": ["a", "b"], "outcome": ["winner", "non_winner"]}
    )
    analytical = tmp_path / "analytical.csv"
    table.to_csv(analytical, index=False)
    monkeypatch.setattr(baseline, "EXPECTED_ROWS", 2)
    monkeypatch.setattr(baseline, "EXPECTED_WINNERS", 1)
    monkeypatch.setattr(baseline, "read_jsonl", partial(read_jsonl, expected_rows=3))
    loaded, counts = baseline.load_data(source, analytical)
    assert counts == {"source_rows": 3, "project_rows": 2}
    assert list(loaded.technology_tags) == [("python",), ()]
    assert list(loaded.is_winner) == [1, 0]
    if column == "project_id":
        table.loc[1, column] = "replacement"
    else:
        table[column] = table[column].iloc[::-1].to_numpy()
    table.to_csv(analytical, index=False)
    with pytest.raises(RuntimeError, match="exactly match" if column == "project_id" else "match the source"):
        baseline.load_data(source, analytical)


def test_event_splits_are_disjoint_and_cover_each_project_once():
    data = pd.DataFrame(
        {
            "project_id": ["a0", "a1", "b0", "b1", "c0", "c1"],
            "hackathon": ["a", "a", "b", "b", "c", "c"],
            "is_winner": [0, 1, 0, 1, 0, 1],
        }
    )
    heldout_ids = []
    for event in sorted(data.hackathon.unique()):
        train, test = split_event(data, event)
        assert set(train.project_id).isdisjoint(test.project_id)
        assert event not in set(train.hackathon)
        assert set(test.hackathon) == {event}
        assert len(train) + len(test) == len(data)
        heldout_ids.extend(test.project_id)
    assert sorted(heldout_ids) == sorted(data.project_id)
    with pytest.raises(RuntimeError, match="both classes"):
        split_event(data.assign(is_winner=0), "a")


def test_encoding_uses_train_vocabulary_and_train_scaler_only():
    train = pd.DataFrame(
        {
            "technology_tags": [("python",), ("python", "react")],
            "technology_count": [1, 2],
            "is_winner": [0, 1],  # Целевая метка не должна попасть в X.
        }
    )
    test = pd.DataFrame(
        {
            "technology_tags": [("react", "unseen", "other"), ()],
            "technology_count": [3, 0],
            "is_winner": [1, 0],
        }
    )
    x_train, x_test, encoder, unseen = encode_technology_fold(train, test)
    assert list(encoder.classes_) == ["python", "react"]
    assert unseen == [2, 0]
    np.testing.assert_array_equal(x_train, [[1, 0, -1], [1, 1, 1]])
    # Среднее train = 1.5, std = 0.5; count включает неизвестные test-теги.
    np.testing.assert_array_equal(x_test, [[0, 1, 3], [0, 0, -3]])
    _, same_x, _, _ = encode_technology_fold(train, test.assign(is_winner=[0, 1]))
    np.testing.assert_array_equal(same_x, x_test)


def test_metrics_use_scores_for_ap_and_decisions_for_confusion_counts():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.4, 0.1])
    result = classification_metrics(y, (scores >= 0.5).astype(int), scores)
    assert (
        result["true_positive"],
        result["false_positive"],
        result["false_negative"],
        result["true_negative"],
    ) == (1, 1, 1, 1)
    assert result["precision"] == result["recall"] == result["f1"] == 0.5
    assert result["average_precision"] == pytest.approx((1 + 2 / 3) / 2)
    no_positives = classification_metrics(y, np.zeros(4, dtype=int), scores)
    assert no_positives["precision"] == no_positives["recall"] == no_positives["f1"] == 0
    assert no_positives["average_precision"] == result["average_precision"]
