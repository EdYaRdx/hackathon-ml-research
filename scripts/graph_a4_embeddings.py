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

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/graph_a4"
PUBLIC = ROOT / "results/graph_a4"
CONFIG = {
    "model": "Qwen/Qwen3-Embedding-0.6B",
    "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "dimension": 128, "chunk_tokens": 512, "batch_size": 32,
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

    def __init__(self, path: Path):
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
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
        self.model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.float16,
                                               attn_implementation="sdpa").eval().to("cuda")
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


def audit(cache: Path):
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
    if sha((ROOT / "experiments/graph_a3_study.py").read_bytes()) != plan["implementation_sha256"]:
        raise ValueError("Вычислительная реализация A3 изменена")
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


def cached(encoder: Encoder, row: dict, *, refresh=False):
    directory = LOCAL / "vectors"
    directory.mkdir(exist_ok=True)
    path = directory / (row["key"] + ".npy")
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists() and not refresh:
        value, info = np.load(path, allow_pickle=False), read_json(meta)
        if value.shape != (CONFIG["dimension"],) or not np.isclose(np.linalg.norm(value), 1, atol=1e-5):
            raise ValueError("Повреждён кэш эмбеддингов")
        if (info.get("content_sha256") != row["content_sha256"] or info.get("status") != "success"
                or info.get("config_sha256") != sha(json.dumps(CONFIG, sort_keys=True).encode())):
            raise ValueError("Метаданные кэша не соответствуют содержимому и конфигурации")
        return value, {**info, "cache_hit": True}
    payload = Path(row["path"]).read_bytes()
    if sha(payload) != row["content_sha256"]:
        raise ValueError("Файл изменился после аудита")
    text, state = clean_text(payload)
    if state["status"] != "ready":
        return None, {**state, "chunks": 0, "tokens": 0, "processed_fraction": 0.0, "cache_hit": False}
    chunks = encoder.tokenize(text)
    begin = perf_counter()
    value = encoder.encode(chunks)
    info = {**state, "status": "success", "chunks": len(chunks), "tokens": sum(map(len, chunks)),
            "processed_fraction": 1.0, "encode_seconds": perf_counter() - begin,
            "content_sha256": row["content_sha256"], "config_sha256": sha(json.dumps(CONFIG, sort_keys=True).encode()),
            "cache_hit": False}
    np.save(path, value, allow_pickle=False)
    write_json(meta, info)
    return value, info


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
    measurement = read_json(PUBLIC / "pilot.json")
    cost = chunks * CONFIG["chunk_tokens"] * measurement["full_batch_seconds"] / measurement["full_batch_tokens"]
    info = {"unique_files": len(unique), "tokens": sum(lengths), "chunks": chunks,
            "maximum_file_tokens": max(lengths), "tokenization_seconds": perf_counter() - begin,
            "estimated_gpu_seconds_full_batches": cost, "existing_cached_vectors": cached_count,
            "projection_files": len(inventory["files"])}
    write_json(PUBLIC / "token_budget.json", info)
    print(json.dumps(info, ensure_ascii=False), flush=True)


def extract(encoder: Encoder):
    inventory = read_json(LOCAL / "inventory.json")
    if inventory["config"] != CONFIG:
        raise ValueError("Сначала повторите аудит для актуальной конфигурации")
    # Общий порядок не зависит от исходов. Пакеты объединяют фрагменты разных
    # файлов; сортировка по длине уменьшает расход на паддинг.
    begin = perf_counter()
    unique = {r["key"]: r for r in inventory["files"] if r["status"] == "ready"}
    pending, chunks, sums, totals, timings = {}, [], {}, {}, {}
    directory = LOCAL / "vectors"
    directory.mkdir(exist_ok=True)
    for key, row in sorted(unique.items()):
        path = directory / (key + ".npy")
        if path.exists() and path.with_suffix(".json").exists():
            continue
        payload = Path(row["path"]).read_bytes()
        if sha(payload) != row["content_sha256"]:
            raise ValueError("Исходник изменился после аудита")
        text, state = clean_text(payload)
        tokens = encoder.tokenize(text)
        total = sum(map(len, tokens))
        pending[key] = {**state, "status": "success", "chunks": len(tokens), "tokens": total,
                        "processed_fraction": 1.0, "content_sha256": row["content_sha256"],
                        "config_sha256": sha(json.dumps(CONFIG, sort_keys=True).encode()), "cache_hit": False}
        sums[key], totals[key], timings[key] = np.zeros(128, dtype=np.float64), total, 0.0
        chunks.extend((len(part), key, i, part) for i, part in enumerate(tokens))
    chunks.sort(key=lambda item: item[:3])
    print(f"Новых уникальных файлов: {len(pending)}, фрагментов: {len(chunks)}, токенов: {sum(totals.values())}", flush=True)
    for start in range(0, len(chunks), CONFIG["batch_size"]):
        batch = chunks[start:start + CONFIG["batch_size"]]
        tick = perf_counter()
        values = encoder.encode_chunks([item[3] for item in batch])
        elapsed = perf_counter() - tick
        for (length, key, _, _), value in zip(batch, values, strict=True):
            sums[key] += value * length
            timings[key] += elapsed / len(batch)
        if start % (32 * 25) == 0:
            print(f"Фрагменты {min(start + 32, len(chunks))}/{len(chunks)}, {perf_counter() - begin:.1f} с", flush=True)
    for key, info in pending.items():
        value = normalize(sums[key] / totals[key])
        np.save(directory / (key + ".npy"), value, allow_pickle=False)
        write_json(directory / (key + ".json"), {**info, "encode_seconds": timings[key]})
    groups = {}
    for row in inventory["files"]:
        groups.setdefault(row["project_id"], []).append(row)
    records = []
    (LOCAL / "projects").mkdir(exist_ok=True)
    for i, (pid, rows) in enumerate(groups.items(), 1):
        vectors, available = [], []
        for row in rows:
            vector, info = cached(encoder, row)
            vectors.append(np.zeros(128, dtype=np.float32) if vector is None else vector)
            available.append(vector is not None)
            records.append({"project_id": pid, "position": row["position"], "loho": row["loho"], **info})
        np.savez_compressed(LOCAL / "projects" / (sha(pid.encode()) + ".npz"),
                            embeddings=np.stack(vectors), available=np.array(available, dtype=bool))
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "pilot", "budget", "extract"))
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.mode == "audit":
        if args.cache is None:
            parser.error("Для аудита нужен путь --cache")
        audit(args.cache)
        return
    if args.mode == "budget":
        budget()
        return
    begin = perf_counter()
    encoder = Encoder(LOCAL / "model")
    encoder.load_seconds = perf_counter() - begin
    (pilot if args.mode == "pilot" else extract)(encoder)


if __name__ == "__main__":
    main()
