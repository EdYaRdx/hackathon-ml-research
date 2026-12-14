"""Версии, целостность и контрольные точки кэша A4; каталог передаётся явно."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from .artifacts import atomic_save_npy, atomic_write_json, read_json, sha, write_json
from .embeddings import CONFIG, RESULT, Encoder, clean_text, vector_digest, verify_model_files
from .recipes import build_recipe, validate_recipe


def config_digest(row: dict | None = None) -> str:
    """Различает подтверждённый новый рецепт и прежний хеш конфигурации."""
    if row is not None and "cache_recipe_sha256" in row:
        return row["cache_recipe_sha256"]
    return sha(json.dumps(CONFIG, sort_keys=True).encode())


def cache_key(content_hash: str, recipe_hash: str | None = None) -> str:
    """Сохраняет историческую формулу ключа только при явном выборе старого режима."""
    suffix = recipe_hash if recipe_hash is not None else json.dumps(CONFIG, sort_keys=True)
    return sha((content_hash + suffix).encode())


def embedding_recipe(model_identity: dict) -> dict:
    """Связывает новый кэш с файлами модели, очисткой текста и реализацией."""
    return {
        "format": "a4-cache-v2",
        "model": model_identity,
        "config": CONFIG.copy(),
        "preprocessing": {
            "version": CONFIG["redaction"],
            "pattern": RESULT.pattern,
            "flags": int(RESULT.flags),
            "encoding": "utf-8-strict",
        },
        "computational_recipe": build_recipe("A4-embeddings"),
    }


def validate_cache_recipe(recipe: dict) -> str:
    """Проверяет новый рецепт, не присваивая старым векторам новое происхождение."""
    validate_recipe(recipe, "A4-embeddings")
    if recipe != embedding_recipe(recipe.get("model", {})):
        raise ValueError("Конфигурация или обработка текста нового кэша изменилась")
    model = recipe.get("model", {})
    if (
        model.get("model") != CONFIG["model"]
        or model.get("revision") != CONFIG["revision"]
        or not model.get("files")
    ):
        raise ValueError("В новом рецепте отсутствует идентичность закреплённой модели")
    return sha(json.dumps(recipe, sort_keys=True).encode())


def prepare_cache(inventory_path: Path, model_path: Path, manifest_path: Path, output: Path) -> None:
    """Создаёт новый инвентарь из исходников; исторические векторы не копируются."""
    model = verify_model_files(model_path, read_json(manifest_path))
    recipe = embedding_recipe(model)
    recipe_hash = validate_cache_recipe(recipe)
    inventory = read_json(inventory_path)
    if inventory["config"] != CONFIG:
        raise ValueError("Для нового кэша нужен инвентарь с той же конфигурацией энкодера")
    rows = []
    for old in inventory["files"]:
        payload = Path(old["path"]).read_bytes()
        if sha(payload) != old["content_sha256"]:
            raise ValueError("Исходник изменился после исторической инвентаризации")
        text, state = clean_text(payload)
        rows.append(
            {
                **old,
                **state,
                "clean_sha256": sha(text.encode()),
                "key": cache_key(sha(payload), recipe_hash),
                "cache_recipe_sha256": recipe_hash,
            }
        )
    # Новый каталог обязателен: никакого обновления метаданных исторического кэша.
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "cache-recipe.json", recipe)
    write_json(
        output / "inventory.json",
        {
            **inventory,
            "files": rows,
            "cache_format": "a4-cache-v2",
            "cache_recipe_sha256": recipe_hash,
            "source_inventory_sha256": sha(inventory_path.read_bytes()),
            "historical_code_identity": "unconfirmed",
        },
    )


def validate_inventory(inventory: dict, *, local: Path, historical: bool) -> None:
    """Не допускает неявное смешивание исторического и нового форматов."""
    if inventory["config"] != CONFIG:
        raise ValueError("Сначала повторите аудит для актуальной конфигурации")
    if "cache_format" not in inventory:
        if not historical:
            raise ValueError("Исторический кэш требует явного режима --historical-recipe")
        if any("cache_recipe_sha256" in row for row in inventory["files"]):
            raise ValueError("Исторический инвентарь содержит ключи нового рецепта")
        return
    if historical or inventory["cache_format"] != "a4-cache-v2":
        raise ValueError("Режим не соответствует формату кэша")
    expected = validate_cache_recipe(read_json(local / "cache-recipe.json"))
    if inventory.get("cache_recipe_sha256") != expected or any(
        row.get("cache_recipe_sha256") != expected for row in inventory["files"]
    ):
        raise ValueError("Инвентарь не соответствует подтверждённому рецепту кэша")


def cached(
    encoder: Encoder | None, row: dict, *, local: Path, refresh: bool = False, historical: bool = False
) -> tuple[np.ndarray | None, dict]:
    """Проверяет запись кэша; старый формат доступен только в историческом режиме."""
    recipe_hash = row.get("cache_recipe_sha256")
    if recipe_hash is None:
        if not historical:
            raise ValueError("Исторический кэш требует явного режима --historical-recipe")
    elif historical or recipe_hash != validate_cache_recipe(read_json(local / "cache-recipe.json")):
        raise ValueError("Запись не соответствует новому рецепту кэша")
    directory = local / "vectors"
    directory.mkdir(exist_ok=True)
    if not {"key", "content_sha256", "path"}.issubset(row):
        raise ValueError("В инвентаре отсутствует ключ содержимого или путь файла")
    expected_key = cache_key(row["content_sha256"], recipe_hash)
    if row["key"] != expected_key:
        raise ValueError("Ключ файла не соответствует хешу содержимого и конфигурации")
    payload = Path(row["path"]).read_bytes()
    if sha(payload) != row["content_sha256"]:
        raise ValueError("Файл изменился после аудита")
    path = directory / (row["key"] + ".npy")
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists() and not refresh:
        value, info = np.load(path, allow_pickle=False), read_json(meta)
        if (
            value.shape != (CONFIG["dimension"],)
            or value.dtype != np.float32
            or not np.isfinite(value).all()
            or not np.isclose(np.linalg.norm(value), 1, atol=1e-5)
        ):
            raise ValueError("Повреждён кэш эмбеддингов")
        if not isinstance(info, dict):
            raise ValueError("Повреждены метаданные кэша эмбеддингов")
        value_hash = vector_digest(value)
        if (
            info.get("content_sha256") != row["content_sha256"]
            or info.get("status") != "success"
            or info.get("config_sha256") != config_digest(row)
            or info.get("vector_sha256") not in (None, value_hash)
        ):
            raise ValueError("Метаданные кэша не соответствуют содержимому и конфигурации")
        # Старые метаданные читаются без миграции: вычисленный сейчас SHA
        # не доказывает происхождение исторического вектора.
        if info.get("vector_sha256") is None and not historical:
            raise ValueError("У нового вектора отсутствует сохранённая контрольная сумма")
        return value, {**info, "cache_hit": True}
    text, state = clean_text(payload)
    if state["status"] != "ready":
        return None, {**state, "chunks": 0, "tokens": 0, "processed_fraction": 0.0, "cache_hit": False}
    if encoder is None:
        raise FileNotFoundError("Нет завершённой записи кэша; проверка не выполняет извлечение")
    if recipe_hash is not None and encoder.model_identity != read_json(local / "cache-recipe.json")["model"]:
        raise ValueError("Энкодер не соответствует модели нового кэша")
    chunks = encoder.tokenize(text)
    begin = perf_counter()
    value = encoder.encode(chunks)
    info = {
        **state,
        "status": "success",
        "chunks": len(chunks),
        "tokens": sum(map(len, chunks)),
        "processed_fraction": 1.0,
        "encode_seconds": perf_counter() - begin,
        "content_sha256": row["content_sha256"],
        "config_sha256": config_digest(row),
        "cache_hit": False,
    }
    info["vector_sha256"] = vector_digest(value)
    atomic_save_npy(path, value)
    atomic_write_json(meta, info)
    return value, info


def chunk_cache_path(key: str, index: int, *, local: Path) -> Path:
    """Определяет файл контрольной точки одного фрагмента внутри заданного кэша."""
    return local / "chunks" / key / f"{index:06d}.npz"


def chunk_fingerprint(tokens: list[int]) -> str:
    """Хеширует именно последовательность токенов, включая их порядок."""
    return sha(np.asarray(tokens, dtype=np.int64).tobytes())


def load_chunk_cache(
    row: dict, index: int, tokens: list[int], chunk_count: int, *, local: Path
) -> np.ndarray | None:
    """Читает проверенный фрагмент; повреждённую контрольную точку удаляет."""
    path = chunk_cache_path(row["key"], index, local=local)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as record:
            value = record["vector"]
            info = json.loads(str(record["metadata"].item()))
        if (
            not isinstance(info, dict)
            or value.shape != (CONFIG["dimension"],)
            or value.dtype != np.float32
            or not np.isfinite(value).all()
            or not np.isclose(np.linalg.norm(value), 1, atol=1e-5)
            or info.get("status") != "success"
            or info.get("content_sha256") != row["content_sha256"]
            or info.get("config_sha256") != config_digest(row)
            or info.get("chunk_index") != index
            or info.get("chunk_count") != chunk_count
            or info.get("chunk_sha256") != chunk_fingerprint(tokens)
            or info.get("vector_sha256") != vector_digest(value)
        ):
            raise ValueError("Повреждена контрольная точка фрагмента")
        return value
    except (FileNotFoundError, EOFError, ValueError, KeyError, BadZipFile, TypeError):
        # Повреждённая запись не используется; фрагмент будет вычислен заново.
        path.unlink(missing_ok=True)
        return None


def save_chunk_cache(
    row: dict, index: int, tokens: list[int], chunk_count: int, value: np.ndarray, *, local: Path
) -> None:
    """Атомарно сохраняет вектор фрагмента вместе с его контрольными суммами."""
    path = chunk_cache_path(row["key"], index, local=local)
    info = {
        "status": "success",
        "content_sha256": row["content_sha256"],
        "config_sha256": config_digest(row),
        "chunk_index": index,
        "chunk_count": chunk_count,
        "chunk_sha256": chunk_fingerprint(tokens),
        "vector_sha256": vector_digest(value),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("wb") as stream:
            np.savez_compressed(
                stream, vector=np.asarray(value, dtype=np.float32), metadata=json.dumps(info, sort_keys=True)
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
