"""Проверки установленной офлайн-точки входа и публичных агрегатов."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def command(tmp_path, *arguments):
    # Запрещаем внешние подключения; установленный пакет ищется вне каталога репозитория.
    (tmp_path / "sitecustomize.py").write_text(
        "import socket\n"
        "def deny(*args, **kwargs):\n    raise RuntimeError('Сеть запрещена в CLI-тесте')\n"
        "socket.create_connection = deny\nsocket.socket.connect = deny\n",
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run(
        [sys.executable, "-B", "-m", "hackathon_ml", *arguments],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )


@pytest.mark.integration
def test_help_without_corpus_or_gpu(tmp_path):
    result = command(tmp_path, "--help")
    assert result.returncode == 0, result.stderr
    assert "demo" in result.stdout and "verify" in result.stdout


@pytest.mark.integration
def test_offline_demo_is_reproducible(tmp_path):
    first, second = command(tmp_path, "demo"), command(tmp_path, "demo")
    assert first.returncode == second.returncode == 0, first.stderr + second.stderr
    assert first.stdout == second.stdout
    result = json.loads(first.stdout)
    assert result["projects"] == 12 and len(result["folds"]) == 3
    assert result["macro_test_ap"] == 1
    assert not (tmp_path / "data").exists()


@pytest.mark.integration
def test_verify_public_results_without_raw_data(tmp_path):
    result = command(tmp_path, "verify", "--results", str(ROOT / "results"))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["files"] == {"csv": 124, "json": 20, "svg": 7}
    assert len(report["comparisons"]) == 11
    assert max(row["max_ap_error"] for row in report["comparisons"]) < 1e-12


@pytest.mark.integration
def test_verify_missing_results_is_an_error(tmp_path):
    result = command(tmp_path, "verify", "--results", str(tmp_path / "absent"))
    assert result.returncode != 0 and "Ошибка" in result.stderr
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("damage", ["macro", "missing_model", "csv", "json", "svg"])
def test_verify_rejects_damaged_artifacts(tmp_path, damage):
    from hackathon_ml.evaluation.public_results import verify_public_results

    results = tmp_path / "results"
    shutil.copytree(ROOT / "results", results)
    if damage in {"macro", "missing_model"}:
        import pandas as pd

        path = results / "graph_a4/summary-a3_loho.csv"
        table = pd.read_csv(path)
        if damage == "macro":
            table.loc[0, "macro_test_ap"] += 0.1
        else:
            table = table.iloc[1:]
        table.to_csv(path, index=False)
    else:
        path = next(results.rglob(f"*.{damage}"))
        path.write_text({"csv": "a,b\n1,2,3\n", "json": "{", "svg": "<svg>"}[damage], encoding="utf-8")
    with pytest.raises(ValueError):
        verify_public_results(results)
