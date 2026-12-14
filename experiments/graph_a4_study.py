"""A4: фиксированное сравнение семантики, масок качества и передачи сообщений."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from graph_a3_study import (
    BATCH,
    EPOCHS,
    LR,
    SEEDS,
    STEP,
    prepare,
)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch_geometric.loader import DataLoader

from hackathon_ml import embedding_cache as embeddings
from hackathon_ml.artifacts import atomic_write_json, digest, digest_ids, read_json, sha, write_json
from hackathon_ml.embeddings import CONFIG
from hackathon_ml.evaluation.graph import fit_frame, fold_metrics, prediction_frame, subset_expanded
from hackathon_ml.features.metadata import encode_metadata_fold
from hackathon_ml.features.technology import encode_technology_fold
from hackathon_ml.gnn import fit_graph_model
from hackathon_ml.gnn import paired_graph_models as paired_models
from hackathon_ml.gnn import predict_graph_probabilities as predict
from hackathon_ml.graph_data import graph_sets
from hackathon_ml.graph_data import graphs_from_projection as graph_inputs
from hackathon_ml.recipes import build_recipe, validate_recipe

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/graph_a4"
PUBLIC = ROOT / "results/graph_a4"


CLASSICAL = (
    "dummy",
    "lr_original",
    "lr_quality",
    "lr_original_quality",
    "lr_semantic",
    "lr_original_semantic",
)
# (семантический вектор, маски качества, табличные признаки)
REPRESENTATIONS = {
    "original": (False, False, False),
    "quality": (False, True, False),
    "semantic": (True, True, False),
    "quality_tabular": (False, True, True),
    "semantic_tabular": (True, True, True),
}
PAIRS = (
    ("gin", "pooling"),
    ("gin_quality", "pooling_quality"),
    ("gin_semantic", "pooling_semantic"),
    ("gin_quality_tabular", "pooling_quality_tabular"),
    ("gin_semantic_tabular", "pooling_semantic_tabular"),
    ("gin_quality", "gin"),
    ("pooling_quality", "pooling"),
    ("gin_semantic", "gin_quality"),
    ("pooling_semantic", "pooling_quality"),
    ("gin_semantic_tabular", "gin_quality_tabular"),
    ("pooling_semantic_tabular", "pooling_quality_tabular"),
    ("lr_semantic", "lr_quality"),
    ("lr_original_quality", "lr_original"),
    ("lr_original_semantic", "lr_original_quality"),
    ("lr_original_semantic", "lr_original"),
    ("gin_semantic_tabular", "lr_original"),
)


@lru_cache(maxsize=1)
def load_inputs(*, historical: bool = False):
    plan_path = ROOT / "data/graph_a3/plan-v1.json"
    plan = read_json(plan_path)
    if digest(plan_path) != read_json(ROOT / "results/graph_a3/model_run.json")["plan_sha256"]:
        raise ValueError("Используйте точный план выполненного A3")
    inv = read_json(LOCAL / "inventory.json")
    embeddings.validate_inventory(inv, historical=historical, local=LOCAL)
    if not historical:
        original_path = ROOT / "data/graph_a4/inventory.json"
        if (
            digest(original_path) != inv.get("source_inventory_sha256")
            or digest(original_path) != read_json(ROOT / "results/graph_a4/audit.json")["inventory_sha256"]
        ):
            raise ValueError("Новый кэш не связан с зафиксированным историческим инвентарём A4")
        original_rows = read_json(original_path)["files"]
        if len(original_rows) != len(inv["files"]):
            raise ValueError("Новый кэш изменил число исходных файлов A4")
        for before, after in zip(original_rows, inv["files"], strict=True):
            if {k: v for k, v in before.items() if k != "key"} != {
                k: v for k, v in after.items() if k not in ("key", "cache_recipe_sha256")
            }:
                raise ValueError("Новый кэш изменил ID, порядок или содержимое исходного инвентаря A4")
    if inv["a3_plan_sha256"] != digest(plan_path) or inv["config"] != CONFIG:
        raise ValueError("Файлы и конфигурация не соответствуют аудиту A4")
    extraction_path = PUBLIC / "extraction.json" if historical else LOCAL / "summaries/extraction.json"
    extraction = read_json(extraction_path)
    if (
        extraction["inventory_sha256"] != digest(LOCAL / "inventory.json")
        or extraction["files"] != len(inv["files"])
        or extraction["success"] != sum(r["status"] == "ready" for r in inv["files"])
    ):
        raise ValueError("Извлечение не соответствует инвентарю")
    manifest_path = ROOT / "data/graph_a3/engineering-v1/manifest.json"
    if digest(manifest_path) != plan["inputs_sha256"]["manifest"]:
        raise ValueError("Манифест A3 изменён")
    manifest = {r["project_id"]: r for r in read_json(manifest_path)["rows"]}
    paths = {
        "source": next((ROOT / "data/raw").glob("devpost-hacks-*.jsonl")),
        "analytical": ROOT / "data/processed/analytical_projects.csv",
    }
    if any(digest(p) != plan["inputs_sha256"][name] for name, p in paths.items()):
        raise ValueError("Исходные аналитические данные не соответствуют A3")
    frame, _, rebuilt = prepare(
        argparse.Namespace(
            manifest=manifest_path, previous=ROOT / "data/graph_corpus/a2-v4/loho-protocol.json", **paths
        )
    )
    if rebuilt != {k: v for k, v in plan.items() if k != "implementation_sha256"}:
        raise ValueError("Разбиения или параметры A3 не воспроизведены")
    if digest(ROOT / "experiments/graph_a3_study.py") != plan["implementation_sha256"]:
        print(
            "SHA реализации A3 отличается от исторического. Входы и весь план A3 воспроизведены.", flush=True
        )
    ids = sorted(pid for f in plan["folds"]["a3_loho"] for pid in f["test_ids"])
    frame = frame.loc[ids]
    graphs = graph_inputs(frame, manifest)
    semantics, quality, project_q = {}, {}, {}
    for pid in ids:
        r = manifest[pid]
        if (r["event"], r["outcome"]) != (frame.at[pid, "hackathon"], frame.at[pid, "outcome"]):
            raise ValueError("Метки или события A3 изменились")
        path = LOCAL / "projects" / (sha(pid.encode()) + ".npz")
        with np.load(path, allow_pickle=False) as data:
            e, mask = data["embeddings"], data["available"]
            if not historical:
                rows = [row for row in inv["files"] if row["project_id"] == pid]
                if (
                    [row["position"] for row in rows] != list(range(len(e)))
                    or "file_keys" not in data
                    or data["file_keys"].tolist() != [row["key"] for row in rows]
                ):
                    raise ValueError("Порядок эмбеддингов не совпадает с новым инвентарём")
                for index, row in enumerate(rows):
                    vector, _ = embeddings.cached(None, row, local=LOCAL)
                    if (
                        mask[index] != (vector is not None)
                        or vector is not None
                        and not np.array_equal(e[index], vector)
                    ):
                        raise ValueError("Проектная матрица не совпадает с новым пофайловым кэшем")
        if (
            e.shape != (graphs.graphs[pid].num_nodes, 128)
            or mask.shape != (len(e),)
            or mask.dtype != bool
            or not np.isfinite(e).all()
            or not np.allclose(np.linalg.norm(e[mask], axis=1), 1, atol=1e-5)
            or np.any(e[~mask] != 0)
        ):
            raise ValueError("Некорректная матрица эмбеддингов или маска доступности")
        scope = (
            r["files"]
            if r["category"] == "full"
            else [f for f in r["files"] if f["state"].startswith("verified")]
        )
        scope = sorted(scope, key=lambda f: f["path"])
        # Первые два индикатора имеют пофайловое подтверждение. Последние четыре
        # относятся к проекту и повторяются у узлов; это не пофайловая диагностика.
        node_q = np.array(
            [
                [
                    f["syntax"] == "syntax_ok",
                    f["state"].startswith("verified"),
                    available,
                    r["category"] == "full",
                    r["file_coverage"],
                    r["byte_coverage"],
                    r["projection"]["import_edges_known"],
                ]
                for f, available in zip(scope, mask, strict=True)
            ],
            dtype=np.float32,
        )
        semantics[pid], quality[pid], project_q[pid] = e, node_q, node_q.mean(axis=0)
    means = {
        pid: (
            semantics[pid][quality[pid][:, 2] == 1].mean(axis=0)
            if np.any(quality[pid][:, 2])
            else np.zeros(128, dtype=np.float32)
        )
        for pid in ids
    }
    # Среднее эмбеддингов не обучается по корпусу. Масштаб исходных признаков,
    # словарь технологий и преобразования метаданных по-прежнему оцениваются на train.
    return plan, graphs, manifest, semantics, quality, project_q, means


def enrich(graphs, ids, semantics, quality, with_semantic: bool, with_quality: bool):
    result = []
    for graph, pid in zip(graphs, ids, strict=True):
        copy = graph.clone()
        values = [graph.x]
        if with_quality:
            values.append(torch.from_numpy(quality[pid]))
        if with_semantic:
            values.append(torch.from_numpy(semantics[pid]))
        copy.x = torch.cat(values, dim=1)
        result.append(copy)
    return result


def arm_name(kind, representation):
    return kind if representation == "original" else kind + "_" + representation


def run_fold(inputs, spec, semantics, quality, project_q, means, raw, fits, *, stage):
    event = spec["event"]
    train, test = (inputs.frame.loc[spec[k]] for k in ("train_ids", "test_ids"))
    tech = encode_technology_fold(train, test)[:2]
    meta = encode_metadata_fold(train, test)[:2]
    blocks = {
        "lr_original": tuple(np.column_stack((tech[i], meta[i])) for i in range(2)),
        "dummy": (np.zeros((len(train), 1)), np.zeros((len(test), 1))),
    }
    blocks["lr_quality"] = tuple(np.stack([project_q[pid] for pid in part.index]) for part in (train, test))
    embedding = tuple(np.stack([means[pid] for pid in part.index]) for part in (train, test))
    blocks["lr_original_quality"] = tuple(
        np.column_stack((blocks["lr_original"][i], blocks["lr_quality"][i])) for i in range(2)
    )
    blocks["lr_semantic"] = tuple(np.column_stack((blocks["lr_quality"][i], embedding[i])) for i in range(2))
    blocks["lr_original_semantic"] = tuple(
        np.column_stack((blocks["lr_original_quality"][i], embedding[i])) for i in range(2)
    )

    def record(method, seed, scores):
        for split, frame, values in zip(("train", "test"), (train, test), scores, strict=True):
            if values.shape != (len(frame),) or not np.isfinite(values).all():
                raise ValueError("Некорректные оценки модели")
            raw.extend(
                (method, event, str(seed), split, pid, int(y), float(p))
                for pid, y, p in zip(frame.index, frame.is_winner, values, strict=True)
            )

    for method in CLASSICAL if stage == "classical" else ():
        x, v = blocks[method]
        model = DummyClassifier(strategy="prior") if method == "dummy" else LogisticRegression(**LR)
        begin = perf_counter()
        model.fit(x, train.is_winner)
        elapsed = perf_counter() - begin
        n_iter = None if method == "dummy" else int(model.n_iter_[0])
        fits.append(
            (
                method,
                event,
                "fixed",
                1 if method == "dummy" else model.coef_.size + 1,
                elapsed,
                n_iter,
                n_iter is None or n_iter < LR["max_iter"],
            )
        )
        record(method, "fixed", (model.predict_proba(x)[:, 1], model.predict_proba(v)[:, 1]))
    if stage == "classical":
        print(f"Классические модели: {event}", flush=True)
        return
    originals = graph_sets(inputs, train, test, blocks)
    for representation, (semantic, masks, tabular) in REPRESENTATIONS.items():
        left, right = (
            enrich(g, part.index, semantics, quality, semantic, masks)
            for g, part in zip(originals, (train, test), strict=True)
        )
        for seed in SEEDS:
            models = paired_models(
                seed, left[0].num_node_features, blocks["lr_original"][0].shape[1] if tabular else 0
            )
            for kind, model in zip(("gin", "pooling"), models, strict=True):
                method = arm_name(kind, representation)
                batches = DataLoader(
                    left, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(seed)
                )
                begin = perf_counter()
                fit_graph_model(model, batches, epochs=EPOCHS, lr=STEP, device="cpu")
                fits.append(
                    (
                        method,
                        event,
                        str(seed),
                        sum(p.numel() for p in model.parameters()),
                        perf_counter() - begin,
                        None,
                        None,
                    )
                )
                record(method, seed, (predict(model, left, BATCH), predict(model, right, BATCH)))
    print(f"Завершено {event}: {len(train)} train, {len(test)} test", flush=True)


def assess(raw, specs, *, classical_only=False):
    """Проверяет ID каждого ответа и рассчитывает ансамблевые и seed-метрики."""
    if raw.duplicated(["model", "event", "seed", "split", "project_id"]).any():
        raise ValueError("Обнаружены повторные прогнозы")
    expected_models = set(CLASSICAL)
    if not classical_only:
        expected_models |= {arm_name(kind, r) for r in REPRESENTATIONS for kind in ("gin", "pooling")}
    if set(raw.model) != expected_models:
        raise ValueError("Получены не все модели")
    expected_rows = sum(len(f["train_ids"]) + len(f["test_ids"]) for f in specs) * (
        len(CLASSICAL) + (len(expected_models) - len(CLASSICAL)) * len(SEEDS)
    )
    if (
        len(raw) != expected_rows
        or not raw.score.between(0, 1).all()
        or raw.groupby("project_id").label.nunique().max() != 1
    ):
        raise ValueError("Лишние прогнозы, неверные вероятности или расхождение меток")
    for model in expected_models:
        seeds = ("fixed",) if model in CLASSICAL else tuple(map(str, SEEDS))
        for spec in specs:
            for split in ("train", "test"):
                for seed in seeds:
                    sub = raw[
                        (raw.model == model)
                        & (raw.event == spec["event"])
                        & (raw.split == split)
                        & (raw.seed == seed)
                    ]
                    if sorted(sub.project_id) != spec[f"{split}_ids"]:
                        raise ValueError("Модели сравниваются на разных проектах")
    ensemble = raw.groupby(["model", "event", "split", "project_id", "label"], as_index=False).score.mean()
    folds = fold_metrics(ensemble, ["model", "event", "split"], 0.5)
    seed_folds = fold_metrics(raw, ["model", "event", "split", "seed"], 0.5)
    seed_summary = seed_folds.groupby(["model", "seed", "split"], as_index=False).average_precision.mean()
    summary = []
    for model, rows in folds.groupby("model"):
        train, test = (rows[rows.split == s] for s in ("train", "test"))
        tp, fp, fn = (int(test[k].sum()) for k in ("true_positive", "false_positive", "false_negative"))
        scores = seed_summary[
            (seed_summary.model == model) & (seed_summary.split == "test")
        ].average_precision
        summary.append(
            {
                "model": model,
                "macro_train_ap": train.average_precision.mean(),
                "macro_test_ap": test.average_precision.mean(),
                "test_projects": int(test.n.sum()),
                "test_winners": int(test.winners.sum()),
                "events": len(test),
                "pooled_precision": tp / (tp + fp) if tp + fp else 0,
                "pooled_recall": tp / (tp + fn) if tp + fn else 0,
                "pooled_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
                "winner_true_positive": tp,
                "seed_sd_macro_ap": scores.std(),
                "seed_min_macro_ap": scores.min(),
                "seed_max_macro_ap": scores.max(),
            }
        )
    return pd.DataFrame(summary), folds, seed_folds, seed_summary, ensemble


def export(raw, specs, series, fits, manifest):
    summary, folds, seeds, seed_summary, ensemble = assess(raw, specs)
    outputs = {
        "summary": summary,
        "fold_metrics": folds,
        "seed_fold_metrics": seeds,
        "seed_summary": seed_summary,
    }
    test = folds[folds.split == "test"].pivot(index="event", columns="model", values="average_precision")
    pairs = [
        (event, model, control, test.at[event, model] - test.at[event, control])
        for event in test.index
        for model, control in PAIRS
    ]
    outputs["contrasts"] = pd.DataFrame(pairs, columns=["event", "model", "control", "delta_ap"])
    outputs["macro_contrasts"] = (
        outputs["contrasts"]
        .groupby(["model", "control"], as_index=False)
        .agg(macro_delta_ap=("delta_ap", "mean"), positive_events=("delta_ap", lambda x: int((x > 0).sum())))
    )
    no_mad = folds[(folds.split == "train") | (folds.event != "madhacks")]
    sensitivity = no_mad[no_mad.split == "test"].groupby("model", as_index=False).average_precision.mean()
    outputs["without_madhacks"] = sensitivity.rename(columns={"average_precision": "macro_test_ap"})
    seed_matrix = seeds[seeds.split == "test"].pivot(
        index=["event", "seed"], columns="model", values="average_precision"
    )
    seed_pairs = []
    for (event, seed), values in seed_matrix.iterrows():
        for model, control in PAIRS:
            if pd.notna(values[model]) and pd.notna(values[control]):
                seed_pairs.append((event, seed, model, control, values[model] - values[control]))
    outputs["paired_seed_contrasts"] = pd.DataFrame(
        seed_pairs, columns=["event", "seed", "model", "control", "delta_ap"]
    )
    # Диагностика по качеству выполняется на исходных OOF без переобучения.
    scored = ensemble[ensemble.split == "test"].copy()
    scored["category"] = scored.project_id.map(lambda pid: manifest[pid]["category"])
    quality_metrics = []
    for _key, group in scored.groupby(["model", "event", "category"]):
        if group.label.nunique() == 2:
            quality_metrics.append(fold_metrics(group, ["model", "event", "category"], 0.5))
    outputs["quality_fold_metrics"] = pd.concat(quality_metrics, ignore_index=True)
    outputs["quality_support"] = (
        scored[scored.model == "dummy"]
        .groupby(["event", "category"], as_index=False)
        .agg(projects=("label", "size"), winners=("label", "sum"))
    )
    for name, frame in outputs.items():
        frame.assign(series=series).to_csv(PUBLIC / f"{name}-{series}.csv", index=False, lineterminator="\n")
    fits.assign(series=series).to_csv(PUBLIC / f"fits-{series}.csv", index=False, lineterminator="\n")
    raw.to_csv(LOCAL / f"predictions-{series}.csv", index=False)


def describe():
    """Считает параметры подготовленных сетей, не обучая их и не загружая Qwen."""
    old = pd.read_csv(ROOT / "results/graph_a3/fits.csv")
    old = old[(old.series == "a3_loho") & (old.model == "lr_original")]
    records = []
    for row in old.itertuples():
        for representation, (semantic, masks, tabular) in REPRESENTATIONS.items():
            width = 19 + 7 * masks + 128 * semantic
            extra = int(row.parameters) - 1 if tabular else 0
            gin, pooling = paired_models(SEEDS[0], width, extra)
            for kind, model in (("gin", gin), ("pooling", pooling)):
                records.append(
                    {
                        "event": row.event,
                        "model": arm_name(kind, representation),
                        "node_features": width,
                        "tabular_features": extra,
                        "parameters": sum(p.numel() for p in model.parameters()),
                        "trained_in_a4": False,
                    }
                )
    pd.DataFrame(records).to_csv(PUBLIC / "model_parameters.csv", index=False)
    print("Числа параметров рассчитаны без обучения", flush=True)


def neural_fold(job):
    """Один независимый LOHO-фолд на процесс. Повторный запуск читает только свой план."""
    global LOCAL, PUBLIC
    series, index, plan_hash, local, public, historical = job
    LOCAL, PUBLIC = Path(local), Path(public)

    # В дочернем процессе проверяется тот же рецепт, что и перед запуском пула.
    if digest(LOCAL / "study-plan.json") != plan_hash:
        raise ValueError("План A4 изменился после формирования задания фолда")
    validate_recipe(read_json(LOCAL / "study-plan.json"), "A4", historical=historical)
    path = LOCAL / "folds" / plan_hash / f"{series}-{index}.json"
    if path.exists():
        saved = read_json(path)
        if sha(json.dumps(saved["data"]).encode()) != saved["sha256"]:
            raise ValueError(f"Повреждён фолд {series}-{index}")
        return saved["data"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan, inputs, _, semantics, quality, project_q, means = load_inputs(historical=historical)
    raw, fits = [], []
    with threadpool_limits(limits=1):
        run_fold(
            inputs,
            plan["folds"][series][index],
            semantics,
            quality,
            project_q,
            means,
            raw,
            fits,
            stage="neural",
        )
    data = [raw, fits]
    atomic_write_json(path, {"data": data, "sha256": sha(json.dumps(data).encode())})
    return data


def main():
    global LOCAL, PUBLIC
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="Число независимых фолдов CPU одновременно")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--describe", action="store_true")
    parser.add_argument("--historical-recipe", action="store_true")
    parser.add_argument("--local", type=Path, help="Новый кэш v2, подготовленный экстрактором")
    args = parser.parse_args()
    if args.historical_recipe:
        if args.freeze or args.describe or args.local is not None:
            parser.error("Исторический режим сохраняет прежний план и строгие проверки SHA")
    else:
        if args.local is None:
            parser.error("Для нового A4 нужен отдельный --local с кэшем v2")
        LOCAL = args.local.resolve()
        if not LOCAL.is_relative_to(ROOT / "data") or LOCAL == (ROOT / "data/graph_a4").resolve():
            parser.error("Новый A4 должен находиться отдельно от исторического data/graph_a4")
        PUBLIC = LOCAL / "study-results"

        embeddings.validate_inventory(read_json(LOCAL / "inventory.json"), historical=False, local=LOCAL)
    load_inputs.cache_clear()
    if args.describe:
        PUBLIC.mkdir(parents=True, exist_ok=True)
        describe()
        return
    plan, inputs, manifest, semantics, quality, project_q, means = load_inputs(
        historical=args.historical_recipe
    )
    extraction_path = (
        PUBLIC / "extraction.json" if args.historical_recipe else LOCAL / "summaries/extraction.json"
    )
    locked = {
        "a3_plan_sha256": digest(ROOT / "data/graph_a3/plan-v1.json"),
        "a3_implementation_expected": plan["implementation_sha256"],
        "a3_implementation_actual": digest(ROOT / "experiments/graph_a3_study.py"),
        "inventory_sha256": digest(LOCAL / "inventory.json"),
        "extraction_sha256": digest(extraction_path),
        "embeddings_implementation_sha256": digest(ROOT / "scripts/graph_a4_embeddings.py"),
        "implementation_sha256": digest(Path(__file__)),
        "encoder": CONFIG,
        "representations": REPRESENTATIONS,
        "classical": CLASSICAL,
        "pairs": PAIRS,
        "a3_neural": plan["neural"],
        "lr": LR,
        "threshold": 0.5,
        "cohort_sha256": digest_ids(sorted(inputs.frame.index)),
        "folds": plan["folds"],
    }
    locked["project_embedding_sha256"] = {
        sha(pid.encode()): digest(LOCAL / "projects" / (sha(pid.encode()) + ".npz"))
        for pid in inputs.frame.index
    }
    locked = json.loads(json.dumps(locked))
    if not args.historical_recipe:
        locked["computational_recipe"] = build_recipe("A4")
        locked["cache_recipe_sha256"] = read_json(LOCAL / "inventory.json")["cache_recipe_sha256"]
    path = LOCAL / "study-plan.json"
    if args.freeze:
        if path.exists():
            raise FileExistsError("План уже зафиксирован; не перезаписывайте его после просмотра test")
        write_json(path, locked)
        # В публичном протоколе нет списков идентификаторов проектов.
        public = {
            **locked,
            "folds": {
                name: [{k: v for k, v in f.items() if not k.endswith("_ids")} for f in folds]
                for name, folds in locked["folds"].items()
            },
        }
        write_json(PUBLIC / "protocol.json", public)
        print("План A4 зафиксирован до обучения", flush=True)
        return
    saved = read_json(path)
    validate_recipe(saved, "A4", historical=args.historical_recipe)
    if saved != locked:
        raise ValueError("Протокол или входы изменились после фиксации")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    begin = perf_counter()
    raws, all_fits = {}, {}
    with threadpool_limits(limits=1):
        for series in ("a3_loho", "fixed_d_reference"):
            raw, fits = [], []
            for spec in plan["folds"][series]:
                run_fold(inputs, spec, semantics, quality, project_q, means, raw, fits, stage="classical")
            raws[series], all_fits[series] = raw, fits
            scored = prediction_frame(raw)
            summary, *_ = assess(scored, plan["folds"][series], classical_only=True)
            summary.to_csv(PUBLIC / f"classical_summary-{series}.csv", index=False)
            scored.to_csv(LOCAL / f"classical-predictions-{series}.csv", index=False)
        print("Все классические сравнения проверены; начало GNN", flush=True)
        jobs = [
            (series, i, digest(path), str(LOCAL), str(PUBLIC), args.historical_recipe)
            for series in raws
            for i in range(len(plan["folds"][series]))
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for (series, *_), (predictions, fits) in zip(jobs, pool.map(neural_fold, jobs), strict=True):
                raws[series].extend(predictions)
                all_fits[series].extend(fits)
        for series in ("a3_loho", "fixed_d_reference"):
            raws[series], all_fits[series] = prediction_frame(raws[series]), fit_frame(all_fits[series])
            export(raws[series], plan["folds"][series], series, all_fits[series], manifest)
    raws["fixed_d_expanded"] = subset_expanded(raws["a3_loho"], plan["folds"]["fixed_d_expanded"])
    expanded_fits = all_fits["a3_loho"][
        all_fits["a3_loho"].event.isin([f["event"] for f in plan["folds"]["fixed_d_expanded"]])
    ]
    export(
        raws["fixed_d_expanded"],
        plan["folds"]["fixed_d_expanded"],
        "fixed_d_expanded",
        expanded_fits,
        manifest,
    )
    write_json(
        PUBLIC / "run.json",
        {
            "wall_seconds": perf_counter() - begin,
            "plan_sha256": digest(path),
            "recipe_format": "historical-v1-unverified" if args.historical_recipe else "computational-v2",
            "device": "cpu",
            "workers": args.workers,
            "threads_per_fit": 1,
            "fits": sum(len(v) for v in all_fits.values()),
            "torch": torch.__version__,
        },
    )


if __name__ == "__main__":
    main()
