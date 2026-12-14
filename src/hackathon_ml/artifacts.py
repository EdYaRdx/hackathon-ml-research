"""Чтение артефактов и различные явно заданные способы контрольного хеширования."""

from __future__ import annotations

import json
import os
from hashlib import file_digest, sha256
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch


def digest(path: Path) -> str:
    """Хеширует файл потоково, не загружая его целиком в память."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict | list:
    """Читает сохранённый JSON без изменения типов и порядка элементов."""
    return json.loads(path.read_bytes())


def tensor_digest(tensor: torch.Tensor) -> str:
    """Хеширует dtype, форму и байты непрерывного CPU-тензора без градиента."""
    cpu = tensor.contiguous().numpy()
    fingerprint = sha256(f"{cpu.dtype}:{cpu.shape}\n".encode())
    fingerprint.update(cpu.tobytes())
    return fingerprint.hexdigest()


def digest_ids(ids: list[str]) -> str:
    """Хеширует упорядоченные ID: перестановка или замена ID меняет результат."""
    return sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def write_new_json(path: Path, payload: dict) -> None:
    """Создаёт новый план; существующий файл и нечисловые NaN запрещены."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def sha(payload: bytes) -> str:
    """Возвращает SHA-256 исходных байтов без дополнительной канонизации."""
    return sha256(payload).hexdigest()


def write_json(path: Path, value: dict | list) -> None:
    """Сохраняет обновляемый JSON; контракт отличается от создания нового плана."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def atomic_write_json(path: Path, value: dict | list) -> None:
    """Публикует метаданные заменой файла, чтобы не оставить частичную запись."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_save_npy(path: Path, value: np.ndarray) -> None:
    """Пишет NumPy-массив в том же каталоге и атомарно заменяет итоговый файл."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("wb") as stream:
            np.save(stream, value, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
