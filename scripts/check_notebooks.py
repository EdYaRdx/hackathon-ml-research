"""Run All во временной копии без data/, API-ключей, внешней Python-сети и CUDA."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIRECTORIES = ("src", "scripts", "experiments", "tests", "reports", "results", "notebooks")
NOTEBOOKS = (
    "research.ipynb",
    "data_analysis.ipynb",
    "ml_baseline.ipynb",
    "logistic_regression.ipynb",
    "gnn_research.ipynb",
    "graphify_robustness.ipynb",
    "graph_semantic_research.ipynb",
)
NETWORK_GUARD = """
import ipaddress
import socket

def local(host):
    if host in (None, 'localhost', '0.0.0.0', '::'):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False

original_resolve = socket.getaddrinfo
original_connect = socket.socket.connect
original_connect_ex = socket.socket.connect_ex

def resolve(host, *args, **kwargs):
    if not local(host):
        raise PermissionError('Внешняя сеть отключена для Run All')
    return original_resolve(host, *args, **kwargs)

def connect(self, address):
    if isinstance(address, tuple) and not local(address[0]):
        raise PermissionError('Внешняя сеть отключена для Run All')
    return original_connect(self, address)

def connect_ex(self, address):
    if isinstance(address, tuple) and not local(address[0]):
        raise PermissionError('Внешняя сеть отключена для Run All')
    return original_connect_ex(self, address)

socket.getaddrinfo = resolve
socket.socket.connect = connect
socket.socket.connect_ex = connect_ex
"""
PROBE = """
from pathlib import Path
import socket
import hackathon_ml

if Path('data').exists():
    raise RuntimeError('В копию попали локальные данные')
if not Path(hackathon_ml.__file__).resolve().is_relative_to((Path.cwd() / 'src').resolve()):
    raise RuntimeError('Импортирован исходный пакет вместо изолированной копии')
try:
    socket.create_connection(('example.org', 443), timeout=.1)
except PermissionError:
    pass
else:
    raise RuntimeError('Блокировка внешней сети не работает')
"""


def run_notebooks(
    root: Path, output: Path, names: list[str] | None = None, *, timeout: int = 180
) -> list[dict]:
    """Выполняет копии и публикует outputs вне проекта только после общего успеха."""
    root, output = root.resolve(), output.resolve()
    if output.is_relative_to(root):
        raise ValueError("Каталог проверочных outputs должен находиться вне исходного проекта")
    if timeout <= 0:
        raise ValueError("Тайм-аут ячейки должен быть положительным")
    selected = list(NOTEBOOKS if names is None else names)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Нужен непустой набор различных ноутбуков")
    for name in selected:
        if Path(name).name != name or Path(name).suffix != ".ipynb":
            raise ValueError(f"Недопустимое имя ноутбука: {name}")
        if not (root / "notebooks" / name).is_file():
            raise FileNotFoundError(f"Не найден опубликованный ноутбук: {name}")
    output.mkdir(parents=True, exist_ok=False)
    reports = []
    with TemporaryDirectory(prefix="isolated-", dir=output) as temporary:
        work = Path(temporary)
        for directory in PUBLIC_DIRECTORIES:
            source = root / directory
            if source.is_dir():
                shutil.copytree(
                    source,
                    work / directory,
                    ignore=shutil.ignore_patterns(
                        "__pycache__", "*.pyc", ".ipynb_checkpoints", "00_data_exploration*"
                    ),
                )
        guard = work / "offline-guard"
        guard.mkdir()
        (guard / "sitecustomize.py").write_text(NETWORK_GUARD, encoding="utf-8")
        environment = {
            name: value
            for name, value in os.environ.items()
            if not re.search(r"TOKEN|SECRET|PASSWORD|CREDENTIAL|KEY$", name, re.I)
        }
        environment.update(
            {
                "PYTHONPATH": os.pathsep.join(str(p) for p in (guard, work / "src")),
                "PYTHONUTF8": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
        )
        kernels = work / "kernels"
        specification = kernels / "research-check"
        specification.mkdir(parents=True)
        (specification / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": [sys.executable, "-B", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                    "display_name": "Изолированная CPU-проверка",
                    "language": "python",
                }
            ),
            encoding="utf-8",
        )
        staged = work / "executed"
        staged.mkdir()
        for name in selected:
            notebook = nbformat.read(work / "notebooks" / name, as_version=4)
            notebook.cells.insert(0, nbformat.v4.new_code_cell(PROBE))
            manager = AsyncKernelManager(
                kernel_name="research-check",
                kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)]),
            )
            client = NotebookClient(notebook, km=manager, timeout=timeout, allow_errors=False)
            # Переданный нами менеджер не принадлежит NotebookClient: без явного
            # cleanup_kc ядро остаётся живым и удерживает рабочий каталог Windows.
            client.execute(cwd=str(work), env=environment, cleanup_kc=True)
            notebook.cells.pop(0)
            nbformat.validate(notebook)
            code = [cell for cell in notebook.cells if cell.cell_type == "code" and cell.source.strip()]
            if any(cell.execution_count is None for cell in code):
                raise RuntimeError(f"Не все ячейки исполнены: {name}")
            nbformat.write(notebook, staged / name)
            reports.append({"notebook": name, "code_cells": len(code), "errors": 0})
        # Одно перемещение каталога отделяет полностью успешный Run All от частичного.
        os.replace(staged, output / "executed")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--notebook", action="append", choices=NOTEBOOKS, help="По умолчанию проверяются все семь"
    )
    parser.add_argument("--output-dir", type=Path, help="Новый каталог вне проекта")
    parser.add_argument("--timeout", type=int, default=180, help="Секунд на одну ячейку")
    args = parser.parse_args()
    # Без явного выходного пути проверочные outputs удаляются после проверки.
    if args.output_dir is None:
        with TemporaryDirectory(prefix="notebook-parent-") as temporary:
            output = Path(temporary) / "run"
            reports = run_notebooks(ROOT, output, args.notebook, timeout=args.timeout)
            print(
                json.dumps(
                    {"notebooks": reports, "outputs": "Временные outputs проверены и удалены"},
                    ensure_ascii=False,
                )
            )
    else:
        reports = run_notebooks(ROOT, args.output_dir, args.notebook, timeout=args.timeout)
        print(
            json.dumps(
                {"notebooks": reports, "outputs": str(args.output_dir / "executed")}, ensure_ascii=False
            )
        )


if __name__ == "__main__":
    main()
