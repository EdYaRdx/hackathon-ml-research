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

CACHE_FORMAT = "a4-cache-v3"
CORPUS_MODE = "corpus-stable-batches-v1"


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
        "format": CACHE_FORMAT,
        "model": model_identity,
        "config": CONFIG.copy(),
        "execution": {
            "mode": CORPUS_MODE,
            "resume": "recompute-full-incomplete-batch-v1",
            "project_assembly": "read-only-validated-vectors",
        },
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
    if recipe.get("format") != CACHE_FORMAT:
        raise ValueError("Несовместимый формат кэша: нужен отдельный a4-cache-v3, без миграции v2")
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
            "cache_format": CACHE_FORMAT,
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
    if historical or inventory["cache_format"] != CACHE_FORMAT:
        raise ValueError("Режим не соответствует формату кэша: для нового расчёта нужен a4-cache-v3")
    expected = validate_cache_recipe(read_json(local / "cache-recipe.json"))
    if inventory.get("cache_recipe_sha256") != expected or any(
        row.get("cache_recipe_sha256") != expected for row in inventory["files"]
    ):
        raise ValueError("Инвентарь не соответствует подтверждённому рецепту кэша")


def cached(
    encoder: Encoder | None,
    row: dict,
    *,
    local: Path,
    refresh: bool = False,
    historical: bool = False,
    batch_plan_sha256: str | None = None,
) -> tuple[np.ndarray | None, dict]:
    """Проверяет запись кэша; старый формат доступен только в историческом режиме."""
    recipe_hash = row.get("cache_recipe_sha256")
    if recipe_hash is None:
        if not historical:
            raise ValueError("Исторический кэш требует явного режима --historical-recipe")
    elif historical or recipe_hash != validate_cache_recipe(read_json(local / "cache-recipe.json")):
        raise ValueError("Запись не соответствует новому рецепту кэша")
    if recipe_hash is not None:
        if refresh:
            raise ValueError("Пофайловое обновление корпусного кэша запрещено; используйте extract")
        if batch_plan_sha256 is None:
            batch_plan_sha256 = load_batch_plan(local)["sha256"]
    directory = local / "vectors"
    if historical:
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
        if recipe_hash is not None and (
            info.get("extraction_mode") != CORPUS_MODE or info.get("batch_plan_sha256") != batch_plan_sha256
        ):
            raise ValueError("Вектор не соответствует плану корпусных батчей")
        return value, {**info, "cache_hit": True}
    text, state = clean_text(payload)
    if state["status"] != "ready":
        return None, {**state, "chunks": 0, "tokens": 0, "processed_fraction": 0.0, "cache_hit": False}
    if recipe_hash is not None:
        raise FileNotFoundError("Нет корпусного вектора; пофайловое извлечение v3 запрещено")
    if encoder is None:
        raise FileNotFoundError("Нет завершённой записи кэша; проверка не выполняет извлечение")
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


def batch_fingerprint(entries: list[dict]) -> str:
    """Связывает состав и порядок батча с токенами каждого фрагмента."""
    return sha(json.dumps(entries, sort_keys=True).encode())


def load_batch_plan(local: Path) -> dict:
    """Проверяет неизменность сохранённого плана и его привязку к инвентарю."""
    document = read_json(local / "batch-plan.json")
    inventory = read_json(local / "inventory.json")
    if not isinstance(document, dict) or set(document) != {"plan", "sha256"}:
        raise ValueError("Повреждён план корпусных батчей")
    plan = document["plan"]
    if (
        not isinstance(plan, dict)
        or document["sha256"] != sha(json.dumps(plan, sort_keys=True).encode())
        or plan.get("format") != "a4-batches-v1"
        or plan.get("mode") != CORPUS_MODE
        or plan.get("inventory_sha256") != sha((local / "inventory.json").read_bytes())
        or plan.get("cache_recipe_sha256") != inventory.get("cache_recipe_sha256")
        or plan.get("batch_size") != CONFIG["batch_size"]
        or not isinstance(plan.get("batches"), list)
    ):
        raise ValueError("План корпусных батчей повреждён или относится к другому инвентарю")
    return document


def bind_batch_plan(local: Path, chunks: list[tuple]) -> dict:
    """Фиксирует все батчи до вычислений; повторный запуск обязан получить тот же план."""
    entries = [
        {"key": key, "index": index, "tokens": length, "tokens_sha256": chunk_fingerprint(part)}
        for length, key, index, part in chunks
    ]
    inventory = read_json(local / "inventory.json")
    plan = {
        "format": "a4-batches-v1",
        "mode": CORPUS_MODE,
        "inventory_sha256": sha((local / "inventory.json").read_bytes()),
        "cache_recipe_sha256": inventory["cache_recipe_sha256"],
        "batch_size": CONFIG["batch_size"],
        "batches": [
            entries[i : i + CONFIG["batch_size"]] for i in range(0, len(entries), CONFIG["batch_size"])
        ],
    }
    document = {"plan": plan, "sha256": sha(json.dumps(plan, sort_keys=True).encode())}
    path = local / "batch-plan.json"
    if path.exists():
        if load_batch_plan(local) != document:
            raise ValueError("План батчей изменился: подготовьте отдельный workspace")
    else:
        # Утраченный план нельзя задним числом приписать существующим векторам.
        if any(
            (local / directory).exists() and any((local / directory).iterdir())
            for directory in ("vectors", "chunks", "projects")
        ):
            raise ValueError(
                "У непустого кэша отсутствует план батчей; автоматическое подтверждение запрещено"
            )
        atomic_write_json(path, document)
    return document


def verify_project_cache(local: Path) -> dict:
    """Сверяет v3-матрицы с пофайловым кэшем; вычисление новых векторов запрещено."""
    inventory = read_json(local / "inventory.json")
    validate_inventory(inventory, local=local, historical=False)
    document = load_batch_plan(local)
    plan_hash = document["sha256"]
    extraction = read_json(local / "summaries/extraction.json")
    if (
        extraction.get("inventory_sha256") != sha((local / "inventory.json").read_bytes())
        or extraction.get("cache_format") != CACHE_FORMAT
        or extraction.get("extraction_mode") != CORPUS_MODE
        or extraction.get("batch_plan_sha256") != plan_hash
        or extraction.get("cache_recipe_sha256") != inventory["cache_recipe_sha256"]
    ):
        raise ValueError("Сводка извлечения не соответствует плану и рецепту v3")
    groups = {}
    for row in inventory["files"]:
        groups.setdefault(row["project_id"], []).append(row)
    if {p.stem for p in (local / "projects").glob("*.npz")} != {sha(pid.encode()) for pid in groups}:
        raise ValueError("Набор проектных матриц содержит пропуски или посторонние файлы")
    successes = 0
    for pid, rows in groups.items():
        with np.load(local / "projects" / (sha(pid.encode()) + ".npz"), allow_pickle=False) as record:
            values, mask = record["embeddings"], record["available"]
            if (
                values.dtype != np.float32
                or values.shape != (len(rows), CONFIG["dimension"])
                or mask.dtype != bool
                or mask.shape != (len(rows),)
                or not np.isfinite(values).all()
                or record["file_keys"].tolist() != [row["key"] for row in rows]
                or str(record["batch_plan_sha256"].item()) != plan_hash
                or str(record["cache_recipe_sha256"].item()) != inventory["cache_recipe_sha256"]
                or [row["position"] for row in rows] != list(range(len(rows)))
            ):
                raise ValueError(f"Проектная матрица не соответствует инвентарю и плану: {pid}")
            for index, row in enumerate(rows):
                vector, _ = cached(None, row, local=local, batch_plan_sha256=plan_hash)
                if mask[index] != (vector is not None) or (
                    vector is not None
                    and not np.array_equal(values[index], vector)
                    or vector is None
                    and np.any(values[index] != 0)
                ):
                    raise ValueError(f"Матрица расходится с пофайловым кэшем: {pid}/{index}")
                successes += int(vector is not None)
    if (extraction.get("files"), extraction.get("projects"), extraction.get("success")) != (
        len(inventory["files"]),
        len(groups),
        successes,
    ):
        raise ValueError("Неполная сводка извлечения v3")
    return {
        "files": len(inventory["files"]),
        "projects": len(groups),
        "success": successes,
        "batch_plan_sha256": plan_hash,
        "cache_format": CACHE_FORMAT,
    }


def load_chunk_cache(
    row: dict,
    index: int,
    tokens: list[int],
    chunk_count: int,
    *,
    local: Path,
    batch_plan_sha256: str | None = None,
    batch_sha256: str | None = None,
) -> np.ndarray | None:
    """Читает проверенный фрагмент; повреждённую контрольную точку удаляет."""
    if row.get("cache_recipe_sha256") is not None and not (batch_plan_sha256 and batch_sha256):
        raise ValueError("Для фрагмента v3 нужны идентификаторы плана и батча")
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
            or row.get("cache_recipe_sha256") is not None
            and (
                info.get("batch_plan_sha256") != batch_plan_sha256 or info.get("batch_sha256") != batch_sha256
            )
        ):
            raise ValueError("Повреждена контрольная точка фрагмента")
        return value
    except (FileNotFoundError, EOFError, ValueError, KeyError, BadZipFile, TypeError):
        # Повреждённая запись не используется; фрагмент будет вычислен заново.
        path.unlink(missing_ok=True)
        return None


def save_chunk_cache(
    row: dict,
    index: int,
    tokens: list[int],
    chunk_count: int,
    value: np.ndarray,
    *,
    local: Path,
    batch_plan_sha256: str | None = None,
    batch_sha256: str | None = None,
) -> None:
    """Атомарно сохраняет вектор фрагмента вместе с его контрольными суммами."""
    if row.get("cache_recipe_sha256") is not None and not (batch_plan_sha256 and batch_sha256):
        raise ValueError("Для фрагмента v3 нужны идентификаторы плана и батча")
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
    if row.get("cache_recipe_sha256") is not None:
        info.update(batch_plan_sha256=batch_plan_sha256, batch_sha256=batch_sha256)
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
