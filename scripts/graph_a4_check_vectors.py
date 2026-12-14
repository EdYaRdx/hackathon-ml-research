"""Проверка всех файлов и проекций A4 по локальному кэшу без вызовов Qwen."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from graph_a4_embeddings import (
    CONFIG,
    LOCAL,
    PUBLIC,
    ROOT,
    cached,
    clean_text,
    read_json,
    sha,
    vector_digest,
    write_json,
)

from hackathon_ml.embedding_cache import verify_project_cache


def verify(*, historical: bool = False, workspace: Path | None = None) -> None:
    """Сверяет строки проектных матриц с инвентарём, исходниками и кэшем."""
    if workspace is not None:
        if historical:
            raise ValueError("Для v3 укажите только --workspace; исторический режим отдельный")
        print(json.dumps(verify_project_cache(workspace.resolve()), ensure_ascii=False))
        return
    inv = read_json(LOCAL / "inventory.json")
    if not historical or "cache_format" in inv:
        raise ValueError("Эта сверка пилота относится к историческому A4; нужен --historical-recipe")
    audit = read_json(PUBLIC / "audit.json")
    extraction = read_json(PUBLIC / "extraction.json")
    if inv["config"] != CONFIG:
        raise ValueError("Конфигурация инвентаря не соответствует историческому A4")
    if (
        not sha((LOCAL / "inventory.json").read_bytes())
        == audit["inventory_sha256"]
        == extraction["inventory_sha256"]
    ):
        raise ValueError("SHA-256 инвентаря расходится с аудитом или извлечением A4")
    manifest = read_json(ROOT / "data/graph_a3/engineering-v1/manifest.json")
    graphs = {r["project_id"]: r for r in manifest["rows"] if r["admit"]["90"]}
    original = read_json(ROOT / "data/graph_corpus/a2-v4/manifest.json")
    objects = {r["project_id"]: r for r in original["rows"]}
    by_project = defaultdict(list)
    for row in inv["files"]:
        by_project[row["project_id"]].append(row)
    if set(graphs) != set(by_project) or len(graphs) != extraction["projects"]:
        raise ValueError("Состав проектов инвентаря не совпадает с допуском A3")
    if {p.stem for p in (LOCAL / "projects").glob("*.npz")} != {sha(pid.encode()) for pid in graphs}:
        raise ValueError("Набор проектных матриц содержит пропуски или посторонние файлы")

    unique, errors = {}, []
    success = loho_success = empty_projects = 0
    for pid, rows in by_project.items():
        g, obj = graphs[pid], objects[pid]
        source = ROOT / "data/graph_corpus/objects" / obj["recipe"] / obj["object"] / "source"
        paths = sorted(
            f["path"] for f in g["files"] if g["category"] == "full" or f["state"].startswith("verified")
        )
        with np.load(LOCAL / "projects" / (sha(pid.encode()) + ".npz"), allow_pickle=False) as data:
            e, mask = data["embeddings"], data["available"]
        if e.dtype != np.float32 or e.shape != (len(rows), CONFIG["dimension"]):
            raise ValueError(f"Некорректная форма или тип матрицы эмбеддингов: {pid}")
        if mask.dtype != bool or mask.shape != (len(rows),):
            raise ValueError(f"Некорректная маска доступности эмбеддингов: {pid}")
        empty_projects += int(not mask.any())
        for i, (row, path, node) in enumerate(zip(rows, paths, g["projection"]["nodes"], strict=True)):
            if row["position"] != i or Path(row["path"]) != source / path:
                raise ValueError(f"Нарушен порядок файлов инвентаря: {pid}/{path}")
            if node[:2] != [Path(path).suffix.lower(), row["bytes"]]:
                raise ValueError(f"Файловый узел не совпадает с инвентарём: {pid}/{path}")
            text, state = clean_text((source / path).read_bytes())
            if sha(text.encode()) != row["clean_sha256"] or state["status"] != row["status"]:
                raise ValueError(f"Изменились очищенный текст или статус файла: {pid}/{path}")
            if mask[i] != (row["status"] == "ready"):
                raise ValueError(f"Маска не соответствует состоянию исходника: {pid}/{path}")
            key = row["key"]
            if mask[i]:
                if not read_json(LOCAL / "vectors" / (key + ".json")).get("vector_sha256"):
                    raise ValueError(f"У вектора отсутствует контрольная сумма: {key}")
            v, info = cached(None, row, historical=True)
            if not mask[i]:
                if v is not None or np.any(e[i]):
                    raise ValueError(f"Недоступный эмбеддинг должен иметь нулевую строку: {pid}/{path}")
                continue
            if not info["cache_hit"] or info["processed_fraction"] != 1 or info["tokens"] <= 0:
                raise ValueError(f"Кэш не содержит завершённого эмбеддинга: {key}")
            if not np.array_equal(e[i], v) or info["vector_sha256"] != vector_digest(v):
                raise ValueError(f"Строка проектной матрицы не совпадает с кэшем: {pid}/{path}")
            if unique.setdefault(key, info) != info:
                raise ValueError(f"Повторное содержимое имеет разные метаданные: {key}")
            errors.append(abs(float(np.linalg.norm(v)) - 1))
            success += 1
            loho_success += int(row["loho"])
    if success != extraction["success"] or len(unique) != extraction["unique_cached_vectors"]:
        raise ValueError("Число успешных и уникальных векторов расходится с извлечением")
    if len(unique) != len({r["content_sha256"] for r in inv["files"] if r["status"] == "ready"}):
        raise ValueError("Ключи уникальных векторов не соответствуют содержимому исходников")
    budget = read_json(PUBLIC / "token_budget.json")
    totals = {k: sum(i[k] for i in unique.values()) for k in ("tokens", "chunks")}
    if any(totals[k] != budget[k] for k in totals):
        raise ValueError("Число токенов или фрагментов расходится с бюджетом A4")
    pilot = read_json(PUBLIC / "pilot.json")["config"]
    reference = sorted(
        (sha((r["content_sha256"] + json.dumps(pilot, sort_keys=True)).encode()), r["key"])
        for r in {r["key"]: r for r in inv["files"] if r["status"] == "ready"}.values()
    )
    reference = sorted(reference, key=lambda x: sha(("a4-pilot:" + x[0]).encode()))[:8]
    if not set(unique).isdisjoint(old for old, _ in reference):
        raise ValueError("Кэш полного расчёта смешан с конфигурацией пилота")

    def vector(key):
        return np.load(LOCAL / "vectors" / (key + ".npy"), allow_pickle=False)

    pairs = [(vector(old), vector(new)) for old, new in reference]
    report = dict(
        projects=len(graphs),
        files=len(inv["files"]),
        unique=len(unique),
        success=success,
        loho_success=loho_success,
        projects_without_embeddings=empty_projects,
        **totals,
        max_norm_error=max(errors),
        pilot_min_cosine=min(float(a @ b) for a, b in pairs),
        pilot_max_abs=max(float(np.max(abs(a - b))) for a, b in pairs),
        encode_seconds=sum(i["encode_seconds"] for i in unique.values()),
    )
    write_json(PUBLIC / "vector_checks.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-recipe", action="store_true")
    parser.add_argument("--workspace", type=Path, help="Проверить новый v3-кэш без извлечения и записи")
    arguments = parser.parse_args()
    verify(historical=arguments.historical_recipe, workspace=arguments.workspace)
