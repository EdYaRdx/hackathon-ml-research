"""Независимые AP-проверки объединяют равные оценки и сохраняют ранжирование."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from hackathon_ml.evaluation.audit import grouped_average_precision, ranking_ap
from hackathon_ml.graph_syntax import measure_syntax


@pytest.mark.parametrize(
    "scores",
    [
        [0.5, 0.5, 0.5, 0.5],
        [0.9, 0.8, 0.7, 0.1],
        [0.1, 0.7, 0.7, 0.9],
        [0.7, 0.7, 0.2, 0.2],
    ],
)
def test_independent_ap_matches_sklearn_with_ties(scores):
    y = np.array([1, 0, 1, 0])
    p = np.array(scores)
    expected = average_precision_score(y, p)
    assert ranking_ap(y, p) == pytest.approx(expected, abs=1e-15)
    assert grouped_average_precision(pd.DataFrame({"label": y, "score": p})) == pytest.approx(
        expected, abs=1e-15
    )


@pytest.mark.parametrize("suffix", ["js", "jsx", "ts", "tsx"])
def test_cst_records_declarations_local_imports_and_calls(suffix):
    rel = f"src/main.{suffix}"
    payload = b"import { f } from './helper';\nexport function run() { return f(); }\n"
    inventory = {rel, f"src/helper.{suffix}"}
    result = measure_syntax(rel, payload, inventory, {})
    assert result.state == "syntax_ok"
    assert result.declarations[("function", 2, "run")] == 1
    assert result.local_imports == ((1, 1, f"src/helper.{suffix}"),)
    assert (2, "f") in result.calls


def test_cst_keeps_unresolved_import_and_anonymous_function_diagnostics():
    result = measure_syntax(
        "main.ts", b"import './absent';\n[1].forEach(() => console.log(1));", {"main.ts"}, {}
    )
    assert result.state == "syntax_ok"
    assert result.unresolved_relative == 1
    assert result.anonymous == 1
    assert result.call_count == 2
