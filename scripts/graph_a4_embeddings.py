"""A4: проверка исторических файлов и локальные семантические представления Qwen."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from experiment_recipe import build_recipe, validate_recipe

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/graph_a4"
PUBLIC = ROOT / "results/graph_a4"
CONFIG = {
    "model": "Qwen/Qwen3-Embedding-0.6B",
    "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "dimension": 128, "chunk_tokens": 512, "batch_size": 8,
    "pooling": "last_nonpadding_token", "reduction": "first_128_then_l2",
    "aggregation": "token_weighted_chunk_mean_then_l2",
    "dtype": "float16", "attention": "sdpa", "padding_side": "left",
    "add_special_tokens": False, "prompt": "", "overlap": 0,
    "truncation": False, "redaction": "competition_result_lines_v1",
    "use_cache": False, "corpus_batch_order": "length_then_content_key_then_chunk_index",
    "deterministic_algorithms": True, "allow_tf32": False,
}
# Удаляется вся строка, даже если упоминание оказалось частью программной логики.
# Правило не использует метки, но не распознаёт все языки и косвенные указания.
RESULT = re.compile(
    r"\b(?:winners?|winning|awards?|prizes?)\b|\bwon\s+(?:the|a|an|first|second|third)\b"
    r"|\b(?:1st|2nd|3rd|first|second|third)\s+place\b"
    r"|победител|наград|призов|занял[аи]?\s+\d+\s*мест", re.I,
)


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def atomic_write_json(path: Path, value) -> None:
    """Publish a JSON sidecar atomically so an interrupted write is never reusable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_save_npy(path: Path, value: np.ndarray) -> None:
    """Write in the destination directory and atomically replace the final file."""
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


def config_digest(row: dict | None = None) -> str:
    """Различает подтверждённый новый рецепт и прежний хеш конфигурации."""
    if row is not None and "cache_recipe_sha256" in row:
        return row["cache_recipe_sha256"]
    return sha(json.dumps(CONFIG, sort_keys=True).encode())


def cache_key(content_hash: str, recipe_hash: str | None = None) -> str:
    """Сохраняет историческую формулу ключа только при явном выборе старого режима."""
    suffix = recipe_hash if recipe_hash is not None else json.dumps(CONFIG, sort_keys=True)
    return sha((content_hash + suffix).encode())


def verify_model_files(path: Path, manifest: dict) -> dict:
    """Сверяет локальные веса и токенизатор с заранее заявленными SHA-256."""
    config = manifest.get("config", {})
    files = manifest.get("model_file_sha256", {})
    required = {"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"}
    if (not isinstance(config, dict) or config.get("model") != CONFIG["model"] or config.get("revision") != CONFIG["revision"]
            or not isinstance(files, dict) or not required <= files.keys()):
        raise ValueError("Манифест не подтверждает закреплённые Qwen и токенизатор")
    if any(not isinstance(name, str) or Path(name).name != name or name in (".", "..")
           or not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
           for name, value in files.items()):
        raise ValueError("Манифест модели содержит некорректное имя файла или SHA-256")
    if {p.name for p in path.iterdir()} != set(files):
        raise ValueError("Набор локальных файлов модели не совпадает с заявленным манифестом")
    for name, expected in files.items():
        item = path / name
        if item.is_symlink() or not item.is_file():
            raise ValueError(f"Файл модели отсутствует или является ссылкой: {name}")
        with item.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 файла модели не совпадает с манифестом: {name}")
    return {"model": config["model"], "revision": config["revision"], "files": files.copy()}


def embedding_recipe(model_identity: dict) -> dict:
    """Связывает новый кэш с файлами модели, очисткой текста и реализацией."""
    return {"format": "a4-cache-v2", "model": model_identity, "config": CONFIG.copy(),
            "preprocessing": {"version": CONFIG["redaction"], "pattern": RESULT.pattern,
                              "flags": int(RESULT.flags), "encoding": "utf-8-strict"},
            "computational_recipe": build_recipe("A4-embeddings")}


def validate_cache_recipe(recipe: dict) -> str:
    """Проверяет новый рецепт, не присваивая старым векторам новое происхождение."""
    validate_recipe(recipe, "A4-embeddings")
    if recipe != embedding_recipe(recipe.get("model", {})):
        raise ValueError("Конфигурация или обработка текста нового кэша изменилась")
    model = recipe.get("model", {})
    if (model.get("model") != CONFIG["model"] or model.get("revision") != CONFIG["revision"]
            or not model.get("files")):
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
        rows.append({**old, **state, "clean_sha256": sha(text.encode()),
                     "key": cache_key(sha(payload), recipe_hash), "cache_recipe_sha256": recipe_hash})
    # Новый каталог обязателен: никакого обновления метаданных исторического кэша.
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "cache-recipe.json", recipe)
    write_json(output / "inventory.json", {**inventory, "files": rows, "cache_format": "a4-cache-v2",
               "cache_recipe_sha256": recipe_hash, "source_inventory_sha256": sha(inventory_path.read_bytes()),
               "historical_code_identity": "unconfirmed"})


def validate_inventory(inventory: dict, *, historical: bool) -> None:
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
    expected = validate_cache_recipe(read_json(LOCAL / "cache-recipe.json"))
    if inventory.get("cache_recipe_sha256") != expected or any(
            row.get("cache_recipe_sha256") != expected for row in inventory["files"]):
        raise ValueError("Инвентарь не соответствует подтверждённому рецепту кэша")


def vector_digest(value: np.ndarray) -> str:
    return sha(np.ascontiguousarray(value, dtype=np.float32).tobytes())


def read_json(path: Path):
    return json.loads(path.read_bytes())


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 0:
        raise ValueError("Эмбеддинг должен быть конечным и ненулевым")
    return (vector / norm).astype(np.float32)


def clean_text(payload: bytes):
    """Строго декодирует UTF-8 и исключает строки с явным указанием результата."""
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        return "", {"status": "invalid_utf8", "removed_lines": 0, "retained_char_fraction": 0.0}
    lines = text.splitlines(keepends=True)
    retained = [line for line in lines if not RESULT.search(line)]
    cleaned = "".join(retained)
    return cleaned, {"status": "ready" if cleaned.strip() else "empty_after_filter",
                     "removed_lines": len(lines) - len(retained),
                     "retained_char_fraction": len(cleaned) / len(text) if text else 0.0}


def chunk_ids(tokens: list[int], size: int = 512) -> list[list[int]]:
    """Без пропусков и перекрытий делит L токенов за O(L) времени и памяти."""
    if size < 1:
        raise ValueError("Размер фрагмента должен быть положительным")
    return [tokens[i:i + size] for i in range(0, len(tokens), size)]


class Encoder:
    """Замороженная модель; вычисляет последний токен и MRL-срез без обучения."""

    def __init__(self, path: Path, manifest_path: Path = ROOT / "results/graph_a4/pilot.json"):
        # Проверяем файлы до загрузки Transformers и до любого нового извлечения.
        self.model_identity = verify_model_files(path, read_json(manifest_path))
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from transformers import AutoModel, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("Для данного пилота требуется доступная CUDA")
        torch.manual_seed(7)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left", trust_remote_code=False)
        self.model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.float16,
                                               attn_implementation="sdpa", trust_remote_code=False).eval().to("cuda")
        self.model.requires_grad_(False)
        self.load_seconds = None

    def tokenize(self, text: str) -> list[list[int]]:
        return chunk_ids(self.tokenizer.encode(text, add_special_tokens=False), CONFIG["chunk_tokens"])

    def encode_chunks(self, chunks: list[list[int]]) -> np.ndarray:
        """Возвращает нормированные 128-мерные строки; пустые фрагменты запрещены."""
        if not chunks or any(not part or len(part) > CONFIG["chunk_tokens"] for part in chunks):
            raise ValueError("Нужны непустые фрагменты в пределах контекста")
        torch = self.torch
        batch = self.tokenizer.pad({"input_ids": chunks}, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            hidden = self.model(**batch, use_cache=False).last_hidden_state[:, -1, :CONFIG["dimension"]].float()
            values = hidden.cpu().numpy()
        return np.stack([normalize(value) for value in values])

    def encode(self, chunks: list[list[int]]) -> np.ndarray:
        embeddings = []
        for i in range(0, len(chunks), CONFIG["batch_size"]):
            embeddings.extend(self.encode_chunks(chunks[i:i + CONFIG["batch_size"]]))
        # Вес последнего короткого фрагмента пропорционален числу его токенов.
        return normalize(np.average(embeddings, axis=0, weights=list(map(len, chunks))))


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
        if (not transfer or plan["implementation_sha256"] != "a0b08ae92c293d2d06d2ee2aedd90285733fb1802c6653bfee89713c4cafbfc0"
                or sha(implementation.replace(b"\r\n", b"\n")) != "267ba7e495440d188ab36501467fe94478d04bb5560a035086827e9581eff2d9"):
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
        if source_digest(payloads) != old["source_tree_sha256"] or sha((obj / "graph.json").read_bytes()) != old["graph_sha256"]:
            raise ValueError("Изменился исторический снимок или граф")
        if (row["event"], row["outcome"]) != (old["hackathon"], old["outcome"]):
            raise ValueError("Изменились событие или метка")
        details = row["files"]
        scope = details if row["category"] == "full" else [d for d in details if d["state"].startswith("verified")]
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
            rows.append({"project_id": pid, "position": position, "path": str(obj / "source" / path),
                         "content_sha256": content_hash, "clean_sha256": sha(text.encode()), "key": key,
                         "bytes": len(payload), "loho": pid in loho, **state})
        projects.append({"project_id": pid, "loho": pid in loho, "category": row["category"],
                         "files": len(paths), "source_sha256": old["source_tree_sha256"]})
    if {r["project_id"] for r in rows if r["loho"]} != loho:
        raise ValueError("Состав A3 LOHO не восстановлен")
    if transfer:
        original = LOCAL / "inventory.json"
        if sha(original.read_bytes()) != "ae12e9a6f1cd62ea6fbb411755c0a737d9e548a8e84789268cc1b626723f10d7":
            raise ValueError("Для переноса нужен исходный инвентарь проверенного архива")
        old = read_json(original)
        if (old["projects"] != projects or old["config"] != {**CONFIG, "batch_size": 32}
                or old["a3_plan_sha256"] != sha(plan_path.read_bytes())):
            raise ValueError("Изменились состав или параметры пилота")
        for before, after in zip(old["files"], rows, strict=True):
            if {**before, "path": after["path"], "key": after["key"]} != after:
                raise ValueError("Изменилось содержание инвентаря")
    LOCAL.mkdir(parents=True, exist_ok=True)
    write_json(LOCAL / "inventory.json", {"files": rows, "projects": projects,
                                         "a3_plan_sha256": sha(plan_path.read_bytes()), "config": CONFIG})
    PUBLIC.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    events = {row["project_id"]: row["event"] for row in read_json(a3_path)["rows"]}
    frame["event"] = frame.project_id.map(events)
    (frame.groupby(["event", "loho"], as_index=False)
     .agg(projects=("project_id", "nunique"), files=("status", "size"),
          ready_files=("status", lambda x: int((x == "ready").sum())),
          empty_files=("status", lambda x: int((x == "empty_after_filter").sum())),
          redacted_lines=("removed_lines", "sum"))
     .to_csv(PUBLIC / "file_coverage.csv", index=False))
    summary = {"projects": len(projects), "loho_projects": len(loho), "files": len(rows),
               "loho_files": int(frame.loho.sum()), "unique_contents": frame.content_sha256.nunique(),
               "unique_ready": frame[frame.status == "ready"].key.nunique(),
               "bytes": int(frame.bytes.sum()), "removed_lines": int(frame.removed_lines.sum()),
               "files_with_redaction": int((frame.removed_lines > 0).sum()),
               "status_counts": frame.status.value_counts().to_dict(), "a3_ids_equal": True,
               "a3_plan_sha256": sha(plan_path.read_bytes()),
               "inventory_sha256": sha((LOCAL / "inventory.json").read_bytes())}
    write_json(PUBLIC / "audit.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def cached(encoder: Encoder | None, row: dict, *, refresh: bool = False, historical: bool = False):
    """Проверяет запись кэша; старый формат доступен только в историческом режиме."""
    recipe_hash = row.get("cache_recipe_sha256")
    if recipe_hash is None:
        if not historical:
            raise ValueError("Исторический кэш требует явного режима --historical-recipe")
    elif historical or recipe_hash != validate_cache_recipe(read_json(LOCAL / "cache-recipe.json")):
        raise ValueError("Запись не соответствует новому рецепту кэша")
    directory = LOCAL / "vectors"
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
        if (value.shape != (CONFIG["dimension"],) or value.dtype != np.float32
                or not np.isfinite(value).all() or not np.isclose(np.linalg.norm(value), 1, atol=1e-5)):
            raise ValueError("Повреждён кэш эмбеддингов")
        if not isinstance(info, dict):
            raise ValueError("Повреждены метаданные кэша эмбеддингов")
        value_hash = vector_digest(value)
        if (info.get("content_sha256") != row["content_sha256"] or info.get("status") != "success"
                or info.get("config_sha256") != config_digest(row)
                or info.get("vector_sha256") not in (None, value_hash)):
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
    if recipe_hash is not None and encoder.model_identity != read_json(LOCAL / "cache-recipe.json")["model"]:
        raise ValueError("Энкодер не соответствует модели нового кэша")
    chunks = encoder.tokenize(text)
    begin = perf_counter()
    value = encoder.encode(chunks)
    info = {**state, "status": "success", "chunks": len(chunks), "tokens": sum(map(len, chunks)),
            "processed_fraction": 1.0, "encode_seconds": perf_counter() - begin,
            "content_sha256": row["content_sha256"], "config_sha256": config_digest(row),
            "cache_hit": False}
    info["vector_sha256"] = vector_digest(value)
    atomic_save_npy(path, value)
    atomic_write_json(meta, info)
    return value, info


def chunk_cache_path(key: str, index: int) -> Path:
    return LOCAL / "chunks" / key / f"{index:06d}.npz"


def chunk_fingerprint(tokens: list[int]) -> str:
    return sha(np.asarray(tokens, dtype=np.int64).tobytes())


def load_chunk_cache(row: dict, index: int, tokens: list[int], chunk_count: int):
    """Return a validated chunk vector, or discard an incomplete/corrupt checkpoint."""
    path = chunk_cache_path(row["key"], index)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as record:
            value = record["vector"]
            info = json.loads(str(record["metadata"].item()))
        if (not isinstance(info, dict) or value.shape != (CONFIG["dimension"],) or value.dtype != np.float32
                or not np.isfinite(value).all() or not np.isclose(np.linalg.norm(value), 1, atol=1e-5)
                or info.get("status") != "success"
                or info.get("content_sha256") != row["content_sha256"]
                or info.get("config_sha256") != config_digest(row)
                or info.get("chunk_index") != index or info.get("chunk_count") != chunk_count
                or info.get("chunk_sha256") != chunk_fingerprint(tokens)
                or info.get("vector_sha256") != vector_digest(value)):
            raise ValueError("Invalid chunk checkpoint")
        return value
    except (FileNotFoundError, EOFError, ValueError, KeyError, BadZipFile, TypeError):
        # A partial/corrupt record is never trusted; the chunk will be recomputed.
        path.unlink(missing_ok=True)
        return None


def save_chunk_cache(row: dict, index: int, tokens: list[int], chunk_count: int, value: np.ndarray) -> None:
    path = chunk_cache_path(row["key"], index)
    info = {"status": "success", "content_sha256": row["content_sha256"],
            "config_sha256": config_digest(row), "chunk_index": index, "chunk_count": chunk_count,
            "chunk_sha256": chunk_fingerprint(tokens), "vector_sha256": vector_digest(value)}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("wb") as stream:
            np.savez_compressed(stream, vector=np.asarray(value, dtype=np.float32),
                                metadata=json.dumps(info, sort_keys=True))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def pilot(encoder: Encoder):
    """Детерминированная выборка по хешам содержимого, без меток и событий."""
    inventory = read_json(LOCAL / "inventory.json")["files"]
    unique = {r["key"]: r for r in inventory if r["status"] == "ready"}
    selection = sorted(unique.values(), key=lambda r: sha(("a4-pilot:" + r["key"]).encode()))[:8]
    begin = perf_counter()
    examples, vector_checks = [], []
    for row in selection:
        value, info = cached(encoder, row, refresh=True)
        examples.append({k: info[k] for k in ("chunks", "tokens", "encode_seconds", "status")})
        vector_checks.append({"sample": len(examples), "dimension": len(value), "norm": float(np.linalg.norm(value)),
                              **{k: info[k] for k in ("chunks", "tokens", "processed_fraction", "retained_char_fraction", "status")}})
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
    pairs = [{"first": a, "second": b, "cosine": float(vectors[a] @ vectors[b])}
             for a, b in (("sum_loop", "sum_builtin"), ("sum_loop", "http"), ("sum_builtin", "http"))]
    pd.DataFrame(pairs).to_csv(PUBLIC / "synthetic_similarity.csv", index=False)
    pd.DataFrame(examples).to_csv(PUBLIC / "pilot_files.csv", index=False)
    pd.DataFrame(vector_checks).to_csv(PUBLIC / "pilot_vectors.csv", index=False)
    metrics = {"files": len(examples), "seconds": perf_counter() - begin,
               "load_seconds": encoder.load_seconds, "dimension": 128, "max_repeat_absolute_error": error,
               "long_chunks": len(encoder.tokenize(synthetic["long"])), "long_processed_fraction": 1.0,
               "empty_status": clean_text(b"")[1]["status"],
               "full_batch_seconds": batch_seconds, "full_batch_tokens": len(sample) * CONFIG["batch_size"],
               "full_batch_repeat_absolute_error": batch_error,
               "gpu": encoder.torch.cuda.get_device_name(0), "cuda": encoder.torch.version.cuda,
               "peak_allocated_bytes": encoder.torch.cuda.max_memory_allocated(),
               "peak_reserved_bytes": encoder.torch.cuda.max_memory_reserved(),
               "estimated_unique_file_seconds": float(np.mean([r["encode_seconds"] for r in examples]) * len(unique)),
               "vector_buffer_bytes": len(unique) * 128 * 4,
               "config": CONFIG,
               "versions": {k: version(k) for k in ("torch", "transformers", "tokenizers", "safetensors", "huggingface-hub", "numpy")}}
    # Точные хеши файлов модели подтверждают локальный снимок фиксированной ревизии.
    model_path = LOCAL / "model"
    metrics["model_file_sha256"] = {p.name: sha(p.read_bytes()) for p in model_path.iterdir() if p.is_file()}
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
        measurement = next(row for row in benchmark["results"]
                           if row["batch_size"] == benchmark["selected_batch_size"])
        batch_seconds = measurement["full_512_batch_median_seconds"]
        batch_tokens = measurement["batch_size"] * CONFIG["chunk_tokens"]
    else:
        pilot_metrics = read_json(PUBLIC / "pilot.json")
        batch_seconds, batch_tokens = pilot_metrics["full_batch_seconds"], pilot_metrics["full_batch_tokens"]
    cost = chunks * CONFIG["chunk_tokens"] * batch_seconds / batch_tokens
    info = {"unique_files": len(unique), "tokens": sum(lengths), "chunks": chunks,
            "maximum_file_tokens": max(lengths), "tokenization_seconds": perf_counter() - begin,
            "estimated_gpu_seconds_full_batches": cost, "existing_cached_vectors": cached_count,
            "projection_files": len(inventory["files"])}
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
        if path.exists() and meta.exists():
            try:
                _, info = cached(None, row, historical=historical)
                if info["cache_hit"]:
                    for checkpoint in (LOCAL / "chunks" / key).glob("*.npz"):
                        checkpoint.unlink(missing_ok=True)
                    continue
            except (EOFError, ValueError, KeyError, BadZipFile):
                # Never consume a bad final entry; recover from validated chunk checkpoints.
                path.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
        elif path.exists() or meta.exists():
            # A crash between the two final-file renames leaves an uncommitted pair.
            path.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
        text, state = clean_text(payload)
        tokens = encoder.tokenize(text)
        if state["status"] != "ready":
            continue
        pending[key] = {"row": row, "tokens": tokens, "state": state, "chunk_seconds": 0.0}
        for i, part in enumerate(tokens):
            if load_chunk_cache(row, i, part, len(tokens)) is None:
                chunks.append((len(part), key, i, part))
    # Идентификатор хранения v2 не меняет прежний порядок полного прохода:
    # для сортировки остаётся ключ содержимого по исторической формуле.
    chunks.sort(key=lambda item: (item[0], cache_key(pending[item[1]]["row"]["content_sha256"]), item[2]))
    print(f"Новых уникальных файлов: {len(pending)}, недостающих фрагментов: {len(chunks)}, "
          f"токенов: {sum(item[0] for item in chunks)}", flush=True)
    for start in range(0, len(chunks), CONFIG["batch_size"]):
        batch = chunks[start:start + CONFIG["batch_size"]]
        tick = perf_counter()
        values = encoder.encode_chunks([item[3] for item in batch])
        elapsed = perf_counter() - tick
        # Keep each completed chunk durable immediately, including when a later
        # batch or process is interrupted.
        for (length, key, index, part), value in zip(batch, values, strict=True):
            save_chunk_cache(pending[key]["row"], index, part, len(pending[key]["tokens"]), value)
            pending[key]["chunk_seconds"] += elapsed / len(batch)
        if start % (CONFIG["batch_size"] * 25) == 0:
            print(f"Фрагменты {start + len(batch)}/{len(chunks)}, {perf_counter() - begin:.1f} с", flush=True)
    for key, item in pending.items():
        row, tokens = item["row"], item["tokens"]
        total = sum(map(len, tokens))
        weighted = np.zeros(CONFIG["dimension"], dtype=np.float64)
        # Match the original length-then-content-key-then-chunk-index reduction order.
        for index, part in sorted(enumerate(tokens), key=lambda entry: (len(entry[1]), entry[0])):
            vector = load_chunk_cache(row, index, part, len(tokens))
            if vector is None:
                raise RuntimeError(f"Отсутствует контрольная точка фрагмента {key}:{index}")
            weighted += vector * len(part)
        value = normalize(weighted / total)
        path = directory / (key + ".npy")
        info = {**item["state"], "status": "success", "chunks": len(tokens), "tokens": total,
                "processed_fraction": 1.0, "encode_seconds": item["chunk_seconds"],
                "content_sha256": row["content_sha256"], "config_sha256": config_digest(row),
                "cache_hit": False, "vector_sha256": vector_digest(value)}
        atomic_save_npy(path, value)
        atomic_write_json(path.with_suffix(".json"), info)
        # The complete file vector is durable; chunk checkpoints can be reclaimed.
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
            vector, info = cached(encoder, row, historical=historical)
            vectors.append(np.zeros(128, dtype=np.float32) if vector is None else vector)
            available.append(vector is not None)
            records.append({"project_id": pid, "position": row["position"], "loho": row["loho"], **info})
        project_path = LOCAL / "projects" / (sha(pid.encode()) + ".npz")
        temp = project_path.with_name(f".{project_path.name}.{os.getpid()}.tmp")
        try:
            with temp.open("wb") as stream:
                metadata = {} if historical else {"file_keys": np.array([row["key"] for row in rows])}
                np.savez_compressed(stream, embeddings=np.stack(vectors), available=np.array(available, dtype=bool), **metadata)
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
        files=("status", "size"), tokens=("tokens", "sum"), chunks=("chunks", "sum"),
        removed_lines=("removed_lines", "sum"))
    counts.to_csv(PUBLIC / "embedding_coverage.csv", index=False)
    write_json(PUBLIC / "extraction.json", {"wall_seconds": perf_counter() - begin,
               "files": len(records), "projects": len(groups), "success": int((diagnostics.status == "success").sum()),
               "inventory_sha256": sha((LOCAL / "inventory.json").read_bytes()),
               "peak_allocated_bytes": encoder.torch.cuda.max_memory_allocated(),
               "peak_reserved_bytes": encoder.torch.cuda.max_memory_reserved(),
               "unique_cached_vectors": len(unique),
               "active_vector_file_bytes": sum((directory / (key + suffix)).stat().st_size
                                                for key in unique for suffix in (".npy", ".json")),
               "project_cache_bytes": sum(p.stat().st_size for p in (LOCAL / "projects").glob("*.npz"))})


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
            print(f"Подготовлен отдельный кэш v2: {workspace}; исторические векторы не перенесены")
            return
        LOCAL, PUBLIC = workspace, workspace / "summaries"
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
