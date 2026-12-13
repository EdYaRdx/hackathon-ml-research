"""Сверка публичных метрик с приватными прогнозами и повтор одного фолда A4."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from graph_a4_study import (LOCAL, PUBLIC, ROOT, CLASSICAL, SEEDS, assess, digest, load_inputs,
                            prediction_frame, read_json, run_fold, subset_expanded, write_json)


def ranking_ap(group):
    # AP в точках смены порога, с объединением всех совпавших оценок.
    ranks = group.groupby("score", sort=True).label.agg(["sum", "size"]).iloc[::-1]
    precision = ranks["sum"].cumsum() / ranks["size"].cumsum()
    return float((precision * ranks["sum"]).sum() / ranks["sum"].sum())


def read(path):
    return pd.read_csv(path, dtype={"project_id": str, "seed": str}, converters={"score": float})


KEY = ["event", "model", "seed", "split", "project_id", "label"]


def compare(first, second):
    a, b = [df.set_index(KEY).score.sort_index() for df in (first, second)]
    assert a.index.is_unique and a.index.equals(b.index)
    return float((a - b).abs().max())


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    plan, inputs, _, semantics, quality, project_q, means = load_inputs()
    locked = read_json(LOCAL / "study-plan.json")
    assert digest(LOCAL / "study-plan.json") == read_json(PUBLIC / "run.json")["plan_sha256"]
    assert locked["folds"] == plan["folds"]
    for field, path in (("implementation", ROOT / "experiments/graph_a4_study.py"),
                        ("embeddings_implementation", ROOT / "scripts/graph_a4_embeddings.py"),
                        ("extraction", PUBLIC / "extraction.json"), ("inventory", LOCAL / "inventory.json")):
        assert locked[field + "_sha256"] == digest(path)
    for key, expected in locked["project_embedding_sha256"].items():
        assert digest(LOCAL / "projects" / (key + ".npz")) == expected

    results = {}
    raw = {s: read(LOCAL / f"predictions-{s}.csv") for s in locked["folds"]}
    for series, specs in locked["folds"].items():
        df = raw[series]
        assert (df.label == df.project_id.map(inputs.frame.is_winner)).all()
        summary, folds, seeds, _, ensemble = assess(df, specs)
        test = ensemble[ensemble.split == "test"]
        assert not test.duplicated(["model", "project_id"]).any()
        assert test.project_id.nunique() == (311 if series == "a3_loho" else 155)
        for name, calculated in (("summary", summary), ("fold_metrics", folds), ("seed_fold_metrics", seeds)):
            saved = read(PUBLIC / f"{name}-{series}.csv").drop(columns="series")
            pd.testing.assert_frame_equal(saved, calculated, check_dtype=False, atol=1e-12, rtol=0)
        diffs = []
        for source, metrics, keys in [(ensemble, folds, ["model", "event", "split"]),
                                      (df, seeds, ["model", "event", "split", "seed"])]:
            reported = metrics.set_index(keys).average_precision
            for key, group in source.groupby(keys):
                diffs.append(abs(ranking_ap(group) - reported.loc[key]))
        assert max(diffs) < 1e-12
        events = folds[folds.split == "test"].pivot(index="event", columns="model", values="average_precision")
        no_mad = read(PUBLIC / f"without_madhacks-{series}.csv").set_index("model")
        np.testing.assert_allclose(no_mad.macro_test_ap, events.drop(index="madhacks", errors="ignore")
                                   .mean().loc[no_mad.index], atol=1e-12, rtol=0)
        fits = read(PUBLIC / f"fits-{series}.csv")
        assert not fits.duplicated(["event", "model", "seed"]).any()
        assert len(fits) == 36 * len(specs) and fits.loc[fits.model.str.startswith("lr_"), "lr_converged"].all()
        if series == "a3_loho":
            parameters = read(PUBLIC / "model_parameters.csv")
            neural = fits[~fits.model.isin(CLASSICAL)]
            paired = neural.merge(parameters, on=["event", "model", "parameters"], validate="many_to_one")
            assert len(paired) == len(neural) == len(parameters) * len(SEEDS)
        for r in read(PUBLIC / f"macro_contrasts-{series}.csv").itertuples():
            delta = events[r.model] - events[r.control]
            assert abs(delta.mean() - r.macro_delta_ap) < 1e-12 and sum(delta > 0) == r.positive_events
        old = read(ROOT / f"data/graph_a3/models-v1/oof-{series}.csv")
        controls = {}
        for model in ["dummy", "lr_original", "gin", "pooling"]:
            controls[model] = compare(df[(df.model == model) & (df.split == "test")], old[old.model == model])
        results[series] = dict(ensemble_oof=len(test), checked_ap=len(diffs),
                               max_ap_error=max(diffs), a3_max_score_difference=controls)
    assert compare(raw["fixed_d_expanded"], subset_expanded(raw["a3_loho"], plan["folds"]["fixed_d_expanded"])) == 0

    # Повтор без загрузки контрольных точек. Первый внешний фолд основного протокола.
    spec = plan["folds"]["a3_loho"][0]
    rows, fits = [], []
    with threadpool_limits(limits=1):
        for stage in ("classical", "neural"):
            run_fold(inputs, spec, semantics, quality, project_q, means, rows, fits, stage=stage)
    assert len(fits) == len(CLASSICAL) + 10 * len(SEEDS)
    original = raw["a3_loho"]
    error = compare(prediction_frame(rows), original[original.event == spec["event"]])
    assert error <= 1e-7
    results["repeat"] = dict(event=spec["event"], fits=len(fits), predictions=len(rows), max_score_error=error)
    parameters.assign(trained_in_a4=True).to_csv(PUBLIC / "model_parameters.csv", index=False, lineterminator="\n")
    write_json(PUBLIC / "verification.json", results)
    print(results)


if __name__ == "__main__":
    main()
