"""A4: проверка исторических файлов и локальные семантические представления Qwen."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from hackathon_ml import embedding_cache as cache
from hackathon_ml.artifacts import atomic_save_npy as atomic_save_npy
from hackathon_ml.artifacts import atomic_write_json as atomic_write_json
from hackathon_ml.artifacts import write_json as write_json
from hackathon_ml.embedding_cache import cache_key as cache_key
from hackathon_ml.embedding_cache import chunk_fingerprint as chunk_fingerprint
from hackathon_ml.embedding_cache import config_digest as config_digest
from hackathon_ml.embedding_cache import embedding_recipe as embedding_recipe
from hackathon_ml.embedding_cache import prepare_cache as prepare_cache
from hackathon_ml.embedding_cache import validate_cache_recipe as validate_cache_recipe
from hackathon_ml.embeddings import CONFIG as CONFIG
from hackathon_ml.embeddings import RESULT as RESULT
from hackathon_ml.embeddings import Encoder as Encoder
from hackathon_ml.embeddings import chunk_ids as chunk_ids
from hackathon_ml.embeddings import clean_text as clean_text
from hackathon_ml.embeddings import normalize as normalize
from hackathon_ml.embeddings import vector_digest as vector_digest
from hackathon_ml.embeddings import verify_model_files as verify_model_files

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/graph_a4"
PUBLIC = ROOT / "results/graph_a4"


def validate_inventory(inventory: dict, *, historical: bool) -> None:
    """Сохраняет прежнюю точку входа с текущим каталогом сценария."""
    cache.validate_inventory(inventory, historical=historical, local=LOCAL)


def cached(
    encoder,
    row: dict,
    *,
    refresh: bool = False,
    historical: bool = False,
    batch_plan_sha256: str | None = None,
):
    """Делегирует проверку кэша, сохраняя прежний интерфейс сценария."""
    return cache.cached(
        encoder, row, refresh=refresh, historical=historical, local=LOCAL, batch_plan_sha256=batch_plan_sha256
    )


def chunk_cache_path(key: str, index: int) -> Path:
    return cache.chunk_cache_path(key, index, local=LOCAL)


def load_chunk_cache(row: dict, index: int, tokens: list[int], chunk_count: int, **batch_context):
    return cache.load_chunk_cache(row, index, tokens, chunk_count, local=LOCAL, **batch_context)


def save_chunk_cache(
    row: dict, index: int, tokens: list[int], chunk_count: int, value: np.ndarray, **batch_context
) -> None:
    cache.save_chunk_cache(row, index, tokens, chunk_count, value, local=LOCAL, **batch_context)


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_bytes())


def audit(cache: Path, *, transfer=False):
    """Сверяет A3, локальные снимки и порядок файлов, не исполняя сторонний код."""
    # Повторно используется проверка инвентаря A3, без повторного запуска парсера.
    from graph_a3 import read_inventory, source_digest

    a3_path = ROOT / "data/graph_a3/engineering-v1/manifest.json"
    plan_path = ROOT / "data/graph_a3/plan-v1.json"
    plan = read_json(plan_path)
    if sha(plan_path.read_bytes()) != read_json(ROOT / "results/graph_a3/model_run.json")["plan_sha256"]:
        raise ValueError("Локальные разбиения не соответствуют выполненному A3")
    if sha(a3_path.read_bytes()) != plan["inputs_sha256"]["manifest"]:
        raise ValueError("Манифест A3 изменился")
    implementation = (ROOT / "experiments/graph_a3_study.py").read_bytes()
    if sha(implementation) != plan["implementation_sha256"]:
        # Только для проверенного переноса с 68c9978. Обычный аудит остаётся строгим.
        if (
            not transfer
            or plan["implementation_sha256"]
            != "a0b08ae92c293d2d06d2ee2aedd90285733fb1802c6653bfee89713c4cafbfc0"
            or sha(implementation.replace(b"\r\n", b"\n"))
            != "267ba7e495440d188ab36501467fe94478d04bb5560a035086827e9581eff2d9"
        ):
            raise ValueError("Вычислительная реализация A3 изменена")
        print("Перенос: SHA кода A3 отличается от плана, проверена версия 68c9978", flush=True)
    a2_path = cache / "a2-v4/manifest.json"
    if sha(a2_path.read_bytes()) != read_json(a3_path)["a2_sha256"]:
        raise ValueError("Манифест кэша не соответствует A3")
    originals = {row["project_id"]: row for row in read_json(a2_path)["rows"]}
    loho = {pid for f in plan["folds"]["a3_loho"] for pid in f["test_ids"]}
    rows, projects = [], []
    for row in read_json(a3_path)["rows"]:
        if not row["admit"]["90"]:
            continue
        pid = row["project_id"]
        old = originals[pid]
        obj = cache / "objects" / old["recipe"] / old["object"]
        if not obj.resolve().is_relative_to((cache / "objects").resolve()):
            raise ValueError("Путь выходит за пределы кэша")
        payloads, _ = read_inventory(obj / "source")
        if (
            source_digest(payloads) != old["source_tree_sha256"]
            or sha((obj / "graph.json").read_bytes()) != old["graph_sha256"]
        ):
            raise ValueError("Изменился исторический снимок или граф")
        if (row["event"], row["outcome"]) != (old["hackathon"], old["outcome"]):
            raise ValueError("Изменились событие или метка")
        details = row["files"]
        scope = (
            details
            if row["category"] == "full"
            else [d for d in details if d["state"].startswith("verified")]
        )
        paths = sorted(d["path"] for d in scope)
        nodes = row["projection"]["nodes"]
        if len(paths) != len(nodes):
            raise ValueError("Не совпадают число узлов и инвентарь файлов")
        for position, (path, node) in enumerate(zip(paths, nodes, strict=True)):
            payload = payloads[path]
            if Path(path).suffix.lower() != node[0] or len(payload) != node[1]:
                raise ValueError("Нарушен порядок файловой проекции")
            text, state = clean_text(payload)
            content_hash = sha(payload)
            key = sha((content_hash + json.dumps(CONFIG, sort_keys=True)).encode())
            rows.append(
                {
                    "project_id": pid,
                    "position": position,
                    "path": str(obj / "source" / path),
                    "content_sha256": content_hash,
                    "clean_sha256": sha(text.encode()),
                    "key": key,
                    "bytes": len(payload),
                    "loho": pid in loho,
                    **state,
                }
            )
        projects.append(
            {
                "project_id": pid,
                "loho": pid in loho,
                "category": row["category"],
                "files": len(paths),
                "source_sha256": old["source_tree_sha256"],
            }
        )
    if {r["project_id"] for r in rows if r["loho"]} != loho:
        raise ValueError("Состав A3 LOHO не восстановлен")
    if transfer:
        original = LOCAL / "inventory.json"
        if sha(original.read_bytes()) != "ae12e9a6f1cd62ea6fbb411755c0a737d9e548a8e84789268cc1b626723f10d7":
            raise ValueError("Для переноса нужен исходный инвентарь проверенного архива")
        old = read_json(original)
        if (
            old["projects"] != projects
            or old["config"] != {**CONFIG, "batch_size": 32}
            or old["a3_plan_sha256"] != sha(plan_path.read_bytes())
        ):
            raise ValueError("Изменились состав или параметры пилота")
        for before, after in zip(old["files"], rows, strict=True):
            if {**before, "path": after["path"], "key": after["key"]} != after:
                raise ValueError("Изменилось содержание инвентаря")
    LOCAL.mkdir(parents=True, exist_ok=True)
    write_json(
        LOCAL / "inventory.json",
        {
            "files": rows,
            "projects": projects,
            "a3_plan_sha256": sha(plan_path.read_bytes()),
            "config": CONFIG,
        },
    )
    PUBLIC.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    events = {row["project_id"]: row["event"] for row in read_json(a3_path)["rows"]}
    frame["event"] = frame.project_id.map(events)
    (
        frame.groupby(["event", "loho"], as_index=False)
        .agg(
            projects=("project_id", "nunique"),
            files=("status", "size"),
            ready_files=("status", lambda x: int((x == "ready").sum())),
            empty_files=("status", lambda x: int((x == "empty_after_filter").sum())),
            redacted_lines=("removed_lines", "sum"),
        )
        .to_csv(PUBLIC / "file_coverage.csv", index=False)
    )
    summary = {
        "projects": len(projects),
        "loho_projects": len(loho),
        "files": len(rows),
        "loho_files": int(frame.loho.sum()),
        "unique_contents": frame.content_sha256.nunique(),
        "unique_ready": frame[frame.status == "ready"].key.nunique(),
        "bytes": int(frame.bytes.sum()),
        "removed_lines": int(frame.removed_lines.sum()),
        "files_with_redaction": int((frame.removed_lines > 0).sum()),
        "status_counts": frame.status.value_counts().to_dict(),
        "a3_ids_equal": True,
        "a3_plan_sha256": sha(plan_path.read_bytes()),
        "inventory_sha256": sha((LOCAL / "inventory.json").read_bytes()),
    }
    write_json(PUBLIC / "audit.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def pilot(encoder: Encoder):
    """Детерминированная выборка по хешам содержимого, без меток и событий."""
    inventory = read_json(LOCAL / "inventory.json")
    validate_inventory(inventory, historical=False)
    if encoder.model_identity != read_json(LOCAL / "cache-recipe.json")["model"]:
        raise ValueError("Энкодер не соответствует модели пилота")
    PUBLIC.mkdir(parents=True, exist_ok=True)
    inventory = inventory["files"]
    unique = {r["key"]: r for r in inventory if r["status"] == "ready"}
    selection = sorted(unique.values(), key=lambda r: sha(("a4-pilot:" + r["key"]).encode()))[:8]
    begin = perf_counter()
    examples, vector_checks = [], []
    for row in selection:
        payload = Path(row["path"]).read_bytes()
        if sha(payload) != row["content_sha256"]:
            raise ValueError("Исходник изменился после аудита")
        text, state = clean_text(payload)
        if state["status"] != "ready":
            raise ValueError("Файл пилота не соответствует инвентарю")
        chunks = encoder.tokenize(text)
        tick = perf_counter()
        # Пилот измеряет пофайловое извлечение и никогда не публикует vectors/.
        value = encoder.encode(chunks)
        info = {
            **state,
            "status": "success",
            "chunks": len(chunks),
            "tokens": sum(map(len, chunks)),
            "encode_seconds": perf_counter() - tick,
            "processed_fraction": 1.0,
        }
        examples.append({k: info[k] for k in ("chunks", "tokens", "encode_seconds", "status")})
        vector_checks.append(
            {
                "sample": len(examples),
                "dimension": len(value),
                "norm": float(np.linalg.norm(value)),
                **{
                    k: info[k]
                    for k in ("chunks", "tokens", "processed_fraction", "retained_char_fraction", "status")
                },
            }
        )
    synthetic = {
        "sum_loop": "def sum_values(values):\n    total = 0\n    for value in values:\n        total += value\n    return total\n",
        "sum_builtin": "def total_numbers(numbers):\n    return sum(numbers)\n",
        "http": "import requests\ndef fetch_page(url):\n    response = requests.get(url, timeout=10)\n    return response.text\n",
        "long": "def square(x):\n    return x * x\n" * 180,
    }
    vectors = {key: encoder.encode(encoder.tokenize(value)) for key, value in synthetic.items()}
    repeated = encoder.encode(encoder.tokenize(synthetic["sum_loop"]))
    error = float(np.max(np.abs(repeated - vectors["sum_loop"])))
    if error > 1e-5 or clean_text(b"")[1]["status"] == "ready":
        raise ValueError("Проверка воспроизводимости или пустого файла не пройдена")
    # Полный пакет проверяется до корпуса: память и скорость без прогрева не
    # характеризуют последующие тысячи фрагментов. Текст здесь синтетический.
    sample = encoder.tokenize(synthetic["long"])[0]
    start = perf_counter()
    batch_vector = encoder.encode_chunks([sample] * CONFIG["batch_size"])
    batch_seconds = perf_counter() - start
    batch_repeat = encoder.encode_chunks([sample] * CONFIG["batch_size"])
    batch_error = float(np.max(np.abs(batch_vector - batch_repeat)))
    if batch_error > 1e-5:
        raise ValueError("Повтор полного пакета не воспроизводится")
    pairs = [
        {"first": a, "second": b, "cosine": float(vectors[a] @ vectors[b])}
        for a, b in (("sum_loop", "sum_builtin"), ("sum_loop", "http"), ("sum_builtin", "http"))
    ]
    pd.DataFrame(pairs).to_csv(PUBLIC / "synthetic_similarity.csv", index=False)
    pd.DataFrame(examples).to_csv(PUBLIC / "pilot_files.csv", index=False)
    pd.DataFrame(vector_checks).to_csv(PUBLIC / "pilot_vectors.csv", index=False)
    metrics = {
        "files": len(examples),
        "seconds": perf_counter() - begin,
        "load_seconds": encoder.load_seconds,
        "dimension": 128,
        "max_repeat_absolute_error": error,
        "long_chunks": len(encoder.tokenize(synthetic["long"])),
        "long_processed_fraction": 1.0,
        "empty_status": clean_text(b"")[1]["status"],
        "full_batch_seconds": batch_seconds,
        "full_batch_tokens": len(sample) * CONFIG["batch_size"],
        "full_batch_repeat_absolute_error": batch_error,
        "gpu": encoder.torch.cuda.get_device_name(0),
        "cuda": encoder.torch.version.cuda,
        "peak_allocated_bytes": encoder.torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": encoder.torch.cuda.max_memory_reserved(),
        "estimated_unique_file_seconds": float(
            np.mean([r["encode_seconds"] for r in examples]) * len(unique)
        ),
        "vector_buffer_bytes": len(unique) * 128 * 4,
        "config": CONFIG,
        "versions": {
            k: version(k)
            for k in ("torch", "transformers", "tokenizers", "safetensors", "huggingface-hub", "numpy")
        },
    }
    # Точные хеши файлов модели подтверждают локальный снимок фиксированной ревизии.
    metrics["model_file_sha256"] = encoder.model_identity["files"].copy()
    write_json(PUBLIC / "pilot.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


def budget():
    """Считает полный объём токенов на CPU до решения о массовом inference."""
    from transformers import AutoTokenizer

    inventory = read_json(LOCAL / "inventory.json")
    if inventory["config"] != CONFIG:
        raise ValueError("Конфигурация отличается от аудита")
    tokenizer = AutoTokenizer.from_pretrained(LOCAL / "model", local_files_only=True)
    unique = {r["key"]: r for r in inventory["files"] if r["status"] == "ready"}
    begin, lengths, chunks, cached_count = perf_counter(), [], 0, 0
    for row in unique.values():
        payload = Path(row["path"]).read_bytes()
        if sha(payload) != row["content_sha256"]:
            raise ValueError("Исходник изменился после аудита")
        text, _ = clean_text(payload)
        tokens = tokenizer.encode(text, add_special_tokens=False)
        lengths.append(len(tokens))
        chunks += len(chunk_ids(tokens))
        cached_count += (LOCAL / "vectors" / (row["key"] + ".npy")).exists()
    benchmark_path = PUBLIC / "gpu_benchmark.json"
    if benchmark_path.exists():
        benchmark = read_json(benchmark_path)
        measurement = next(
            row for row in benchmark["results"] if row["batch_size"] == benchmark["selected_batch_size"]
        )
        batch_seconds = measurement["full_512_batch_median_seconds"]
        batch_tokens = measurement["batch_size"] * CONFIG["chunk_tokens"]
    else:
        pilot_metrics = read_json(PUBLIC / "pilot.json")
        batch_seconds, batch_tokens = pilot_metrics["full_batch_seconds"], pilot_metrics["full_batch_tokens"]
    cost = chunks * CONFIG["chunk_tokens"] * batch_seconds / batch_tokens
    info = {
        "unique_files": len(unique),
        "tokens": sum(lengths),
        "chunks": chunks,
        "maximum_file_tokens": max(lengths),
        "tokenization_seconds": perf_counter() - begin,
        "estimated_gpu_seconds_full_batches": cost,
        "existing_cached_vectors": cached_count,
        "projection_files": len(inventory["files"]),
    }
    write_json(PUBLIC / "token_budget.json", info)
    print(json.dumps(info, ensure_ascii=False), flush=True)


def extract(encoder: Encoder, *, historical: bool = False):
    inventory = read_json(LOCAL / "inventory.json")
    validate_inventory(inventory, historical=historical)
    if not historical and encoder.model_identity != read_json(LOCAL / "cache-recipe.json")["model"]:
        raise ValueError("Энкодер не соответствует модели нового кэша")
    PUBLIC.mkdir(parents=True, exist_ok=True)
    # Общий порядок не зависит от исходов. Пакеты объединяют фрагменты разных
    # файлов; сортировка по длине уменьшает расход на паддинг.
    begin = perf_counter()
    unique = {r["key"]: r for r in inventory["files"] if r["status"] == "ready"}
    pending, chunks = {}, []
    directory = LOCAL / "vectors"
    directory.mkdir(exist_ok=True)
    for key, row in sorted(unique.items()):
        if cache_key(row["content_sha256"], row.get("cache_recipe_sha256")) != key:
            raise ValueError("Неверный ключ инвентаря")
        payload = Path(row["path"]).read_bytes()
        if sha(payload) != row["content_sha256"]:
            raise ValueError("Исходник изменился после аудита")
        path = directory / (key + ".npy")
        meta = path.with_suffix(".json")
        if historical and path.exists() and meta.exists():
            try:
                _, info = cached(None, row, historical=historical)
                if info["cache_hit"]:
                    for checkpoint in (LOCAL / "chunks" / key).glob("*.npz"):
                        checkpoint.unlink(missing_ok=True)
                    continue
            except (EOFError, ValueError, KeyError, BadZipFile):
                # Повреждённую итоговую запись восстанавливаем из проверенных фрагментов.
                path.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
        elif historical and (path.exists() or meta.exists()):
            # Сбой между публикацией NPY и JSON оставляет незавершённую пару.
            path.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
        text, state = clean_text(payload)
        tokens = encoder.tokenize(text)
        if state["status"] != "ready":
            continue
        pending[key] = {"row": row, "tokens": tokens, "state": state, "chunk_seconds": 0.0}
        for i, part in enumerate(tokens):
            if not historical or load_chunk_cache(row, i, part, len(tokens)) is None:
                chunks.append((len(part), key, i, part))
    # Версия хранения не меняет прежний порядок полного прохода:
    # для сортировки остаётся ключ содержимого по исторической формуле.
    chunks.sort(key=lambda item: (item[0], cache_key(pending[item[1]]["row"]["content_sha256"]), item[2]))
    plan_hash, completed, batch_contexts = None, set(), {}
    if not historical:
        document = cache.bind_batch_plan(LOCAL, chunks)
        plan_hash = document["sha256"]
        for key, row in unique.items():
            try:
                cached(None, row, batch_plan_sha256=plan_hash)
                completed.add(key)
            except (FileNotFoundError, EOFError, ValueError, KeyError, BadZipFile):
                # Повреждённая запись восстанавливается только по корпусному плану.
                (directory / (key + ".npy")).unlink(missing_ok=True)
                (directory / (key + ".json")).unlink(missing_ok=True)
    print(
        f"Новых уникальных файлов: {len(pending)}, недостающих фрагментов: {len(chunks)}, "
        f"токенов: {sum(item[0] for item in chunks)}",
        flush=True,
    )
    for start in range(0, len(chunks), CONFIG["batch_size"]):
        batch = chunks[start : start + CONFIG["batch_size"]]
        if not historical:
            entries = document["plan"]["batches"][start // CONFIG["batch_size"]]
            context = {"batch_plan_sha256": plan_hash, "batch_sha256": cache.batch_fingerprint(entries)}
            for _, key, index, _ in batch:
                batch_contexts[key, index] = context
            missing = any(
                key not in completed
                and load_chunk_cache(pending[key]["row"], index, part, len(pending[key]["tokens"]), **context)
                is None
                for _, key, index, part in batch
            )
            if not missing:
                continue
            # Даже один отсутствующий фрагмент требует того же полного батча:
            # удалять готовых соседей из входа энкодера нельзя.
        tick = perf_counter()
        values = encoder.encode_chunks([item[3] for item in batch])
        elapsed = perf_counter() - tick
        # Сохраняем завершённый фрагмент сразу, чтобы пережить сбой следующего батча.
        for (_length, key, index, part), value in zip(batch, values, strict=True):
            save_chunk_cache(
                pending[key]["row"],
                index,
                part,
                len(pending[key]["tokens"]),
                value,
                **batch_contexts.get((key, index), {}),
            )
            pending[key]["chunk_seconds"] += elapsed / len(batch)
        if start % (CONFIG["batch_size"] * 25) == 0:
            print(f"Фрагменты {start + len(batch)}/{len(chunks)}, {perf_counter() - begin:.1f} с", flush=True)
    for key, item in pending.items():
        if not historical and key in completed:
            continue
        row, tokens = item["row"], item["tokens"]
        total = sum(map(len, tokens))
        weighted = np.zeros(CONFIG["dimension"], dtype=np.float64)
        # Сохраняем исторический порядок суммирования по длине и индексу фрагмента.
        for index, part in sorted(enumerate(tokens), key=lambda entry: (len(entry[1]), entry[0])):
            vector = load_chunk_cache(row, index, part, len(tokens), **batch_contexts.get((key, index), {}))
            if vector is None:
                raise RuntimeError(f"Отсутствует контрольная точка фрагмента {key}:{index}")
            weighted += vector * len(part)
        value = normalize(weighted / total)
        path = directory / (key + ".npy")
        info = {
            **item["state"],
            "status": "success",
            "chunks": len(tokens),
            "tokens": total,
            "processed_fraction": 1.0,
            "encode_seconds": item["chunk_seconds"],
            "content_sha256": row["content_sha256"],
            "config_sha256": config_digest(row),
            "cache_hit": False,
            "vector_sha256": vector_digest(value),
        }
        if not historical:
            info.update(extraction_mode=cache.CORPUS_MODE, batch_plan_sha256=plan_hash)
        atomic_save_npy(path, value)
        atomic_write_json(path.with_suffix(".json"), info)
        # Готовый вектор опубликован; его фрагменты больше не нужны.
        for index in range(len(tokens)):
            chunk_path = chunk_cache_path(key, index)
            chunk_path.unlink(missing_ok=True)
    groups = {}
    for row in inventory["files"]:
        groups.setdefault(row["project_id"], []).append(row)
    records = []
    (LOCAL / "projects").mkdir(exist_ok=True)
    for i, (pid, rows) in enumerate(groups.items(), 1):
        vectors, available = [], []
        for row in rows:
            vector, info = cached(
                encoder if historical else None, row, historical=historical, batch_plan_sha256=plan_hash
            )
            vectors.append(np.zeros(128, dtype=np.float32) if vector is None else vector)
            available.append(vector is not None)
            records.append({"project_id": pid, "position": row["position"], "loho": row["loho"], **info})
        project_path = LOCAL / "projects" / (sha(pid.encode()) + ".npz")
        temp = project_path.with_name(f".{project_path.name}.{os.getpid()}.tmp")
        try:
            with temp.open("wb") as stream:
                metadata = (
                    {}
                    if historical
                    else {
                        "file_keys": np.array([row["key"] for row in rows]),
                        "batch_plan_sha256": plan_hash,
                        "cache_recipe_sha256": inventory["cache_recipe_sha256"],
                    }
                )
                np.savez_compressed(
                    stream,
                    embeddings=np.stack(vectors),
                    available=np.array(available, dtype=bool),
                    **metadata,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, project_path)
        finally:
            temp.unlink(missing_ok=True)
        if i % 10 == 0:
            print(f"Обработано {i}/{len(groups)} проектов, {perf_counter() - begin:.1f} с", flush=True)
    pd.DataFrame(records).to_csv(LOCAL / "file_diagnostics.csv", index=False)
    diagnostics = pd.DataFrame(records)
    counts = diagnostics.groupby(["loho", "status"], as_index=False).agg(
        files=("status", "size"),
        tokens=("tokens", "sum"),
        chunks=("chunks", "sum"),
        removed_lines=("removed_lines", "sum"),
    )
    counts.to_csv(PUBLIC / "embedding_coverage.csv", index=False)
    write_json(
        PUBLIC / "extraction.json",
        {
            **(
                {}
                if historical
                else {
                    "cache_format": cache.CACHE_FORMAT,
                    "extraction_mode": cache.CORPUS_MODE,
                    "batch_plan_sha256": plan_hash,
                    "cache_recipe_sha256": inventory["cache_recipe_sha256"],
                }
            ),
            "wall_seconds": perf_counter() - begin,
            "files": len(records),
            "projects": len(groups),
            "success": int((diagnostics.status == "success").sum()),
            "inventory_sha256": sha((LOCAL / "inventory.json").read_bytes()),
            "peak_allocated_bytes": encoder.torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": encoder.torch.cuda.max_memory_reserved(),
            "unique_cached_vectors": len(unique),
            "active_vector_file_bytes": sum(
                (directory / (key + suffix)).stat().st_size for key in unique for suffix in (".npy", ".json")
            ),
            "project_cache_bytes": sum(p.stat().st_size for p in (LOCAL / "projects").glob("*.npz")),
        },
    )

    if not historical:
        for key in unique:
            for checkpoint in (LOCAL / "chunks" / key).glob("*.npz"):
                checkpoint.unlink(missing_ok=True)


def main():
    global LOCAL, PUBLIC
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "transfer", "pilot", "budget", "prepare", "extract"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--historical-recipe", action="store_true")
    parser.add_argument("--workspace", type=Path, help="Отдельный каталог нового кэша внутри data/")
    parser.add_argument("--inventory", type=Path, default=LOCAL / "inventory.json")
    parser.add_argument("--model", type=Path, default=LOCAL / "model")
    parser.add_argument("--model-manifest", type=Path, default=ROOT / "results/graph_a4/pilot.json")
    args = parser.parse_args()
    if args.mode in ("audit", "transfer", "budget"):
        if not args.historical_recipe or args.workspace is not None:
            parser.error("Исторические команды требуют --historical-recipe и сохраняют прежние проверки SHA")
    else:
        if args.historical_recipe or args.workspace is None:
            parser.error("Новое извлечение требует отдельный --workspace и подтверждённый рецепт v2")
        workspace = args.workspace.resolve()
        if not workspace.is_relative_to(ROOT / "data") or workspace == (ROOT / "data/graph_a4").resolve():
            parser.error("Новый кэш должен находиться внутри data/, отдельно от исторического data/graph_a4")
        if args.mode == "prepare":
            prepare_cache(args.inventory, args.model, args.model_manifest, workspace)
            print(f"Подготовлен отдельный кэш v3: {workspace}; исторические векторы не перенесены")
            return
        LOCAL, PUBLIC = workspace, workspace / ("pilot" if args.mode == "pilot" else "summaries")
        validate_inventory(read_json(LOCAL / "inventory.json"), historical=False)
    if args.mode in ("audit", "transfer"):
        if args.cache is None:
            parser.error("Для аудита нужен путь --cache")
        audit(args.cache.resolve(), transfer=args.mode == "transfer")
        return
    if args.mode == "budget":
        budget()
        return
    begin = perf_counter()
    encoder = Encoder(args.model, args.model_manifest)
    encoder.load_seconds = perf_counter() - begin
    (pilot if args.mode == "pilot" else extract)(encoder)


if __name__ == "__main__":
    main()
