"""Изолированное выполнение ноутбуков без сети и локального корпуса."""

import nbformat
import pytest
from nbclient.exceptions import CellExecutionError

from scripts.check_notebooks import run_notebooks


def project(tmp_path, source):
    root = tmp_path / "project"
    (root / "notebooks").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "data/private.json").write_text("нельзя копировать", encoding="utf-8")
    package = root / "src/hackathon_ml"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('"""Изолированная тестовая копия."""', encoding="utf-8")
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source)])
    nbformat.write(notebook, root / "notebooks/example.ipynb")
    return root


@pytest.mark.integration
def test_notebook_runs_offline_without_private_data(tmp_path):
    root = project(
        tmp_path,
        """
from pathlib import Path
import os, socket
if Path('data').exists():
    raise RuntimeError('Скопированы частные данные')
if any('API_KEY' in name for name in os.environ):
    raise RuntimeError('В ядро переданы ключи')
try:
    socket.create_connection(('example.org', 443))
except PermissionError:
    print('Сеть заблокирована')
else:
    raise RuntimeError('Разрешена внешняя сеть')
print(2 + 2)
""",
    )
    before = (root / "notebooks/example.ipynb").read_bytes()
    output = tmp_path / "output"
    report = run_notebooks(root, output, ["example.ipynb"], timeout=60)
    assert report[0]["code_cells"] == 1
    executed = nbformat.read(output / "executed/example.ipynb", as_version=4)
    assert executed.cells[0].outputs[0].text == "Сеть заблокирована\n4\n"
    assert (root / "notebooks/example.ipynb").read_bytes() == before
    assert not list(output.rglob("private.json"))


@pytest.mark.integration
def test_failed_notebook_does_not_publish_successful_outputs(tmp_path):
    root = project(tmp_path, "raise ValueError('Намеренная ошибка')")
    output = tmp_path / "output"
    with pytest.raises(CellExecutionError):
        run_notebooks(root, output, ["example.ipynb"], timeout=60)
    assert not (output / "executed").exists()


def test_notebook_output_cannot_overwrite_project(tmp_path):
    root = project(tmp_path, "print(1)")
    with pytest.raises(ValueError):
        run_notebooks(root, root / "results", ["example.ipynb"])


def test_notebook_name_cannot_escape_directory(tmp_path):
    root = project(tmp_path, "print(1)")
    with pytest.raises(ValueError):
        run_notebooks(root, tmp_path / "output", ["../outside.ipynb"])
