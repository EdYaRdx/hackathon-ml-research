"""Проверки отбора редких тегов по обучению и выбора по внутренним разбиениям."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hackathon_ml.features.metadata import METADATA_FEATURES

functions = runpy.run_path(str(Path(__file__).resolve().parents[1] / "experiments/regularization_study.py"))


def test_rare_tag_filter_ignores_validation_frequencies():
    train = pd.DataFrame({name: [1.0, 1.0, 1.0] for name in METADATA_FEATURES})
    train["technology_tags"] = [("python", "rare-a"), ("python", "rare-b"), ("python",)]
    train["technology_count"] = [2, 2, 1]
    validation = train.iloc[[0]].copy()
    validation["technology_tags"] = [("rare-a", "unseen")]
    validation["description_words"] = 10000.0
    variants, frequencies = functions["build_variants"](train, validation)
    np.testing.assert_array_equal(sorted(frequencies), [1, 1, 3])
    assert variants["control"][0].shape == (3, 13)
    assert variants["compact"][0].shape == (3, 9)
    assert variants["compact_min_df3"][0].shape == (3, 7)
    many_validation = pd.concat([validation] * 10, ignore_index=True)
    other, _ = functions["build_variants"](train, many_validation)
    for name in variants:
        np.testing.assert_array_equal(variants[name][0], other[name][0])


def test_selection_rejects_unconverged_candidates_and_prefers_control_in_tie():
    scores = pd.DataFrame(
        [
            {"variant": "compact", "C": 0.1, "converged": True, "validation_ap": 0.3},
            {"variant": "control", "C": 1.0, "converged": True, "validation_ap": 0.3},
            {"variant": "compact_min_df3", "C": 10.0, "converged": False, "validation_ap": 0.9},
        ]
    )
    selected = functions["choose_candidate"](scores)
    assert selected["variant"] == "control" and selected["C"] == 1.0


def test_nested_validation_rejects_outer_event_before_encoding(tmp_path, monkeypatch):
    run = functions["run_study"]
    frame = pd.DataFrame({"hackathon": ["outer"], "is_winner": [1]})
    monkeypatch.setitem(run.__globals__, "load_data", lambda *args: (frame, None))
    # Имитируем дефект разбиения: внешнее событие осталось во внутреннем train.
    monkeypatch.setitem(run.__globals__, "split_event", lambda *args: (frame, frame))
    with pytest.raises(ValueError, match="Внешнее тестовое событие"):
        run(tmp_path / "new-results")
