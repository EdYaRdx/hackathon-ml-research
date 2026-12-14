#!/usr/bin/env python3
"""Повтор технологического эксперимента во временном каталоге и сверка CSV.

Данные не скачиваются. Для дробных столбцов atol=rtol=1e-10; остальные
столбцы должны совпадать точно. Отсутствие локальных данных — ошибка.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-10


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="hackathon-baseline-") as temporary:
        output = Path(temporary)
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "experiments" / "technology_baseline.py"),
                    "--output-dir",
                    str(output),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env={**os.environ, "PYTHONUTF8": "1"},
            )
        except subprocess.CalledProcessError as error:
            raise SystemExit(error.stderr or error.stdout) from error
        checked = []
        saved_csvs = sorted((ROOT / "results" / "baseline").glob("*.csv"))
        if not saved_csvs:
            raise FileNotFoundError("Не найдены исторические CSV для сверки технологического эксперимента")
        for saved in saved_csvs:
            repeated = output / saved.relative_to(ROOT)
            expected = pd.read_csv(saved)
            actual = pd.read_csv(repeated)
            if list(actual.columns) != list(expected.columns):
                raise ValueError(f"Состав или порядок столбцов расходится с историческим CSV: {saved.name}")
            floating = list(expected.select_dtypes(include="floating").columns)
            exact = [column for column in expected if column not in floating]
            assert_frame_equal(actual[exact], expected[exact], check_exact=True)
            np.testing.assert_allclose(
                actual[floating], expected[floating], atol=TOLERANCE, rtol=TOLERANCE, equal_nan=True
            )
            checked.append(saved.name)
        result = pd.read_csv(output / "results/baseline/technology_baseline_results.csv")
        macro = result.groupby("model")["average_precision"].mean()
        counts = result.groupby("model")[["true_positive", "false_positive", "false_negative"]].sum()
        pooled = {}
        for model, row in counts.iterrows():
            tp, fp, fn = row
            pooled[model] = {
                "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
                "recall": float(tp / (tp + fn)),
                "f1": float(2 * tp / (2 * tp + fp + fn)),
            }
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "csvs": checked,
                    "atol": TOLERANCE,
                    "rtol": TOLERANCE,
                    "macro_ap": macro.to_dict(),
                    "pooled": pooled,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
