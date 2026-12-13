"""Проверка всех файлов и проекций A4 по локальному кэшу без вызовов Qwen."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from graph_a4_embeddings import (CONFIG, LOCAL, PUBLIC, ROOT, cached, clean_text, read_json,
                                 sha, vector_digest, write_json)


def verify():
    inv = read_json(LOCAL / "inventory.json")
    audit = read_json(PUBLIC / "audit.json")
    extraction = read_json(PUBLIC / "extraction.json")
    assert inv["config"] == CONFIG
    assert sha((LOCAL / "inventory.json").read_bytes()) == audit["inventory_sha256"] == extraction["inventory_sha256"]
    manifest = read_json(ROOT / "data/graph_a3/engineering-v1/manifest.json")
    graphs = {r["project_id"]: r for r in manifest["rows"] if r["admit"]["90"]}
    original = read_json(ROOT / "data/graph_corpus/a2-v4/manifest.json")
    objects = {r["project_id"]: r for r in original["rows"]}
    by_project = defaultdict(list)
    for row in inv["files"]:
        by_project[row["project_id"]].append(row)
    assert set(graphs) == set(by_project) and len(graphs) == extraction["projects"]
    assert {p.stem for p in (LOCAL / "projects").glob("*.npz")} == {sha(pid.encode()) for pid in graphs}

    unique, errors = {}, []
    success = loho_success = empty_projects = 0
    for pid, rows in by_project.items():
        g, obj = graphs[pid], objects[pid]
        source = ROOT / "data/graph_corpus/objects" / obj["recipe"] / obj["object"] / "source"
        paths = sorted(f["path"] for f in g["files"] if g["category"] == "full" or f["state"].startswith("verified"))
        with np.load(LOCAL / "projects" / (sha(pid.encode()) + ".npz"), allow_pickle=False) as data:
            e, mask = data["embeddings"], data["available"]
        assert e.dtype == np.float32 and e.shape == (len(rows), CONFIG["dimension"])
        assert mask.dtype == bool and mask.shape == (len(rows),)
        empty_projects += int(not mask.any())
        for i, (row, path, node) in enumerate(zip(rows, paths, g["projection"]["nodes"], strict=True)):
            assert row["position"] == i and Path(row["path"]) == source / path
            assert node[:2] == [Path(path).suffix.lower(), row["bytes"]]
            text, state = clean_text((source / path).read_bytes())
            assert sha(text.encode()) == row["clean_sha256"] and state["status"] == row["status"]
            assert mask[i] == (row["status"] == "ready")
            key = row["key"]
            if mask[i]:
                assert read_json(LOCAL / "vectors" / (key + ".json")).get("vector_sha256")
            v, info = cached(None, row)
            if not mask[i]:
                assert v is None and not np.any(e[i])
                continue
            assert info["cache_hit"] and info["processed_fraction"] == 1 and info["tokens"] > 0
            assert np.array_equal(e[i], v) and info["vector_sha256"] == vector_digest(v)
            assert unique.setdefault(key, info) == info
            errors.append(abs(float(np.linalg.norm(v)) - 1))
            success += 1
            loho_success += int(row["loho"])
    assert success == extraction["success"] and len(unique) == extraction["unique_cached_vectors"]
    assert len(unique) == len({r["content_sha256"] for r in inv["files"] if r["status"] == "ready"})
    budget = read_json(PUBLIC / "token_budget.json")
    totals = {k: sum(i[k] for i in unique.values()) for k in ("tokens", "chunks")}
    assert all(totals[k] == budget[k] for k in totals)
    pilot = read_json(PUBLIC / "pilot.json")["config"]
    reference = sorted((sha((r["content_sha256"] + json.dumps(pilot, sort_keys=True)).encode()), r["key"])
                       for r in {r["key"]: r for r in inv["files"] if r["status"] == "ready"}.values())
    reference = sorted(reference, key=lambda x: sha(("a4-pilot:" + x[0]).encode()))[:8]
    assert set(unique).isdisjoint(old for old, _ in reference)
    def vector(key):
        return np.load(LOCAL / "vectors" / (key + ".npy"), allow_pickle=False)
    pairs = [(vector(old), vector(new)) for old, new in reference]
    report = dict(projects=len(graphs), files=len(inv["files"]), unique=len(unique), success=success,
                  loho_success=loho_success, projects_without_embeddings=empty_projects, **totals,
                  max_norm_error=max(errors), pilot_min_cosine=min(float(a @ b) for a, b in pairs),
                  pilot_max_abs=max(float(np.max(abs(a-b))) for a, b in pairs),
                  encode_seconds=sum(i["encode_seconds"] for i in unique.values()))
    write_json(PUBLIC / "vector_checks.json", report)
    print(report)


if __name__ == "__main__":
    verify()
