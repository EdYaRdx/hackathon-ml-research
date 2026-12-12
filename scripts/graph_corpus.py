"""Build a local corpus of qualified structural Graphify graphs from pinned Devpost records."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time

import psutil

from graph_corpus_inputs import (Candidate, Excluded, REPO_NAME, download_archive, github, load_candidates,
                                 pick_commit, stage_archive, utc)
from graph_features import FEATURES, extract_graph_features

HERE = Path(__file__).resolve().parent
PARSER_TIMEOUT = 60
PARSER_RSS_CAP = 480 * 1024**2


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        json.dump(payload, out, ensure_ascii=False, indent=2)
        out.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def checked_object(path: Path, expected: dict) -> dict:
    record = read_json(path / "result.json")
    if any(record[key] != value for key, value in expected.items()):
        raise ValueError(f"Snapshot cache identity mismatch: {path.name}")
    if record.get("graph_sha256"):
        warning = path / "warning_review.json"
        verified = extract_graph_features(path / "graph.json", path / "source", path / "parser.log",
                                          warning if warning.is_file() else None)
        if (any(verified.get(key) != record.get(key) for key in
                ("graph_sha256", "parser_log_sha256", "source_tree_sha256"))
                or record["usable_for_ml"] and not verified["usable_for_ml"]):
            raise ValueError(f"Snapshot cache artifact mismatch: {path.name}")
    return record


def completed_features(item: Path) -> dict:
    preliminary = read_json(item / "features.json")
    log = item / "parser.log"
    if sha256(log.read_text(encoding="utf-8").encode()).hexdigest() == preliminary["parser_log_sha256"]:
        return preliminary
    # A shutdown warning may arrive after the worker's own qualification.
    # A review bound to the earlier log cannot attest to the final one.
    final = extract_graph_features(item / "graph.json", item / "source", log)
    warning = item / "warning_review.json"
    if warning.is_file():
        warning.rename(item / "warning_review_pre_exit.json")
    if not preliminary["usable_for_ml"]:
        final.update({key: None for key in FEATURES})
        final.update(usable_for_ml=False, exclusion_reason=preliminary["exclusion_reason"])
    for key in ("cst_checked_files", "cst_error_files", "graph_nodes", "graph_edges", "graph_bytes"):
        if key in preliminary:
            final[key] = preliminary[key]
    return {**final, "parser_log_after_exit_changed": True}


def exceeds_windows_path(path: Path) -> bool:
    return os.name == "nt" and len(str(path).encode("utf-16-le")) // 2 >= 260


def run_worker(python: Path, item: Path) -> dict:
    environment = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    environment["PYTHONHASHSEED"] = "0"
    start = time.perf_counter()
    peak = 0
    limit_reason = ""
    with (item / "parser.log").open("wb") as err, (item / "parser.stdout").open("wb") as out:
        with subprocess.Popen([str(python), "-s", "-B", "-X", "utf8", str(HERE / "graphify_worker.py"),
                               str(item / "source"), str(item)], cwd=HERE.parent, env=environment,
                              stdout=out, stderr=err) as child:
            process = psutil.Process(child.pid)
            while child.poll() is None:
                try:
                    tree = [process, *process.children(recursive=True)]
                except psutil.NoSuchProcess:
                    break
                rss = 0
                for member in tree:
                    try:
                        rss += member.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak, rss)
                if rss > PARSER_RSS_CAP or time.perf_counter() - start > PARSER_TIMEOUT:
                    limit_reason = "graphify_memory_cap" if rss > PARSER_RSS_CAP else "graphify_timeout"
                    for member in reversed(tree):
                        try:
                            member.kill()
                        except psutil.NoSuchProcess:
                            pass
                    break
                try:
                    child.wait(timeout=0.075)
                except subprocess.TimeoutExpired:
                    pass
            child.wait()
    stats = {"parser_seconds": time.perf_counter() - start, "parser_peak_rss_bytes": peak,
             "parser_exit_code": child.returncode}
    if limit_reason or child.returncode:
        return {**stats, "usable_for_ml": False,
                "exclusion_reason": limit_reason or "graphify_process_failed"}
    return {**stats, **completed_features(item)}


def snapshot(record: dict, boundary: dict, path: Path) -> None:
    if path.is_file():
        cached = read_json(path)
        if any(cached[key] != record[key] for key in ("rank", "project_id", "hackathon", "outcome", "declared_repos", "cutoff")):
            raise ValueError(f"Cached snapshot candidate mismatch at rank {record['rank']}")
        record.update(cached)
        return
    slug = record["declared_repos"][0]
    started = time.perf_counter()
    try:
        meta = github(f"repos/{slug}")
        resolved = str(meta["full_name"]).lower()
        if not REPO_NAME.fullmatch(resolved) or type(meta["id"]) is not int:
            raise Excluded("invalid_repository_response")
        record.update(repo_id=meta["id"], resolved_repo=resolved, default_branch=meta["default_branch"],
                      repository_created_at=meta["created_at"], repository_available=meta["private"] is False,
                      github_fork=meta["fork"], github_size_kib=meta["size"], github_checked_at=now())
        if not record["repository_available"]:
            raise Excluded("repository_not_public")
        if record["github_fork"]:
            source = meta.get("source") or meta.get("parent") or {}
            record["fork_source_repo_id"] = source.get("id")
            raise Excluded("github_fork")
        record.update(pick_commit(resolved, boundary, meta["created_at"]))
    finally:
        record["github_seconds"] = time.perf_counter() - started
    atomic_json(path, record)


def graph_object(record: dict, directory: Path, python: Path, recipe: str) -> dict:
    identity = {"repo_id": record["repo_id"], "sha": record["sha"], "recipe": recipe}
    destination = directory / f"{record['repo_id']}-{record['sha']}"
    if destination.exists():
        return checked_object(destination, identity)
    with TemporaryDirectory(prefix="work-", dir=directory) as tmp:
        item = Path(tmp) / "object"
        item.mkdir()
        started = time.perf_counter()
        try:
            archive = download_archive(record["resolved_repo"], record["sha"])
            source = item / "source"
            try:
                stats = stage_archive(archive, source)
            except OSError as exc:
                if (exc.filename and exceeds_windows_path(Path(exc.filename))
                        and (isinstance(exc, FileNotFoundError) or getattr(exc, "winerror", 0) == 206)):
                    raise Excluded("archive_windows_path_limit") from None
                raise
            if any(exceeds_windows_path(destination / "source" / entry.relative_to(source))
                   for entry in source.rglob("*")):
                raise Excluded("archive_windows_path_limit")
        finally:
            record["archive_seconds"] = time.perf_counter() - started
        stats.update(identity, archive_seconds=record["archive_seconds"], **run_worker(python, item))
        atomic_json(item / "result.json", stats)
        try:
            item.rename(destination)
        except FileExistsError:
            return checked_object(destination, identity)
    return stats


def collect(rank: int, candidate: Candidate, owners: dict, boundaries: dict,
            run: Path, objects: Path, python: Path, recipe: str) -> tuple[dict, bool]:
    checkpoint = run / f"{rank:05d}.json"
    snapshot_path = run / f"{rank:05d}.snapshot.json"
    boundary = boundaries[candidate.hackathon]
    identity = {"rank": rank, "project_id": candidate.project_id, "hackathon": candidate.hackathon,
                "outcome": candidate.outcome, "declared_repos": list(candidate.repos), "cutoff": boundary}
    if checkpoint.is_file():
        previous = read_json(checkpoint)
        if any(previous[key] != value for key, value in identity.items()):
            raise ValueError(f"Candidate checkpoint mismatch at rank {rank}")
        if previous["status"] != "retryable":
            if previous.get("object"):
                try:
                    artifact = checked_object(objects / previous["object"], {"repo_id": previous["repo_id"],
                                                                            "sha": previous["sha"], "recipe": recipe})
                    if previous.get("graph_sha256") != artifact.get("graph_sha256"):
                        raise ValueError(f"Candidate graph hash mismatch at rank {rank}")
                except (ValueError, FileNotFoundError):
                    # Preserve the old checkpoint for audit, but never publish it as a valid object.
                    previous.update({key: None for key in FEATURES})
                    previous.update(previous_exclusion_reason=previous.get("exclusion_reason"),
                                    status="excluded", usable_for_ml=False, exclusion_reason="cache_artifact_mismatch",
                                    graph_sha256=None, source_tree_sha256=None)
                    return previous, False
            return previous, True
    record = {**identity, "historical_commit_found": False, "historical_eligible": False,
              "strict_eligible": False, "repository_available": False}
    start = time.perf_counter()
    try:
        if any(len(owners[slug]) > 1 for slug in candidate.repos):
            raise Excluded("duplicate_declared_repository")
        if len(candidate.repos) != 1:
            raise Excluded("ambiguous_repository")
        snapshot(record, boundary, snapshot_path)
        graph = graph_object(record, objects, python, recipe)
        record.update(graph, object=f"{record['repo_id']}-{record['sha']}")
        record["status"] = "qualified" if graph["usable_for_ml"] else "excluded"
    except Excluded as exc:
        record.update(status="retryable" if exc.retryable else "excluded", exclusion_reason=exc.reason)
    record["processing_seconds"] = time.perf_counter() - start
    atomic_json(checkpoint, record)
    return record, False


def apply_duplicates(records: list[dict]) -> dict:
    """Exclude every observed participant, including participants already qualified in a smaller prefix."""
    audit = {}
    for key in ("repo_id", "sha", "source_tree_sha256"):
        groups = defaultdict(list)
        for row in records:
            if row.get(key):
                groups[row[key]].append(row)
        conflicts = [group for group in groups.values() if len(group) > 1]
        audit[key] = {"groups": len(conflicts), "projects": sum(map(len, conflicts)),
                      "cross_hackathon_groups": sum(len({r["hackathon"] for r in group}) > 1 for group in conflicts)}
        for group in conflicts:
            for row in group:
                row.setdefault("duplicate_conflicts", []).append(key)
                if row["status"] == "qualified":
                    row.update(status="excluded", exclusion_reason=f"duplicate_{key}")
    for row in records:
        row["retrospective_eligible"] = bool(row["status"] == "qualified" and row["historical_eligible"])
    return audit


def summarize(rows: list[dict], owners: dict, labeled: list[Candidate], runtime: dict) -> dict:
    by_event = defaultdict(Counter)
    for item in labeled:
        by_event[item.hackathon].update(("labeled", "linked" if item.repos else "no_link", f"labeled_{item.outcome}"))
    reason = Counter()
    for row in rows:
        counts = by_event[row["hackathon"]]
        counts.update(("candidates", f"candidates_{row['outcome']}"))
        for name, value in (("public", row["repository_available"]), ("snapshots", bool(row.get("sha"))),
                            ("historical_commits", row["historical_commit_found"]), ("parsed_graphs", bool(row.get("graph_sha256"))),
                            ("qualified", row["status"] == "qualified"), ("retrospective", row["retrospective_eligible"])):
            if value:
                counts.update((name, f"{name}_{row['outcome']}"))
        if row.get("exclusion_reason"):
            reason[row["exclusion_reason"]] += 1
    dup = [group for group in owners.values() if len(group) > 1]
    frequencies = {f"{name}_totals": sum(c[name] for c in by_event.values())
                   for name in ("candidates", "linked", "public", "snapshots", "historical_commits", "parsed_graphs", "qualified", "retrospective")}
    return {**runtime, **frequencies, "eligible_events": [e for e, c in sorted(by_event.items()) if c["retrospective"] >= 20
            and c["retrospective_winner"] >= 5 and c["retrospective_non_winner"] >= 5],
            "by_event": dict(sorted(by_event.items())), "exclusions": dict(sorted(reason.items())),
            "declared_duplicates": {"groups": len(dup), "projects": len({r.project_id for g in dup for r in g}),
                                    "cross_hackathon_groups": sum(len({r.hackathon for r in g}) > 1 for g in dup)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cutoffs", type=Path, default=HERE / "graph_corpus_cutoffs.json")
    parser.add_argument("--cache", type=Path, default=Path("data/graph_corpus"))
    parser.add_argument("--graphify-python", type=Path, required=True)
    parser.add_argument("--limit", type=int, required=True, help="Cumulative prefix, not number of additional candidates")
    parser.add_argument("--resume-run", help="Continue a previous run after a collector-only update")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    candidates, owners, labeled = load_candidates(args.source)
    boundaries = read_json(args.cutoffs)
    if set(boundaries) != {item.hackathon for item in labeled}:
        parser.error("cutoff table must cover exactly the labeled events")
    for boundary in boundaries.values():
        if boundary["cutoff_utc"]:
            utc(boundary["cutoff_utc"])
    if not 1 <= args.limit <= len(candidates) or not 1 <= args.workers <= 8:
        parser.error(f"limit must be 1..{len(candidates)}, workers 1..8")
    python = args.graphify_python.resolve(strict=True)
    lock = HERE.parent / "requirements-graphify.txt"
    pins = dict(line.split("==") for line in lock.read_text(encoding="utf-8").splitlines() if "==" in line)
    probe = "import json,platform,sys; from importlib.metadata import version; p=json.loads(sys.argv[1]); print(json.dumps([platform.python_version(),{n:version(n) for n in p}]))"
    runtime = json.loads(subprocess.check_output([str(python), "-I", "-B", "-c", probe, json.dumps(pins)], timeout=15))
    if runtime != ["3.12.14", pins]:
        parser.error("Graphify environment does not match pinned Python and parser versions")
    recipe_files = [HERE / name for name in ("graph_corpus_inputs.py", "graphify_worker.py", "graph_features.py")]
    recipe_files.append(HERE.parent / "requirements-graphify.txt")
    worker_policy = f"process-tree-rss-v1:{PARSER_RSS_CAP}:{PARSER_TIMEOUT}:"
    recipe = sha256((worker_policy + "".join(digest(path) for path in recipe_files)).encode()).hexdigest()[:20]
    lineage = {"source_sha256": digest(args.source), "cutoffs_sha256": digest(args.cutoffs),
               "pipeline_sha256": digest(Path(__file__)), "recipe": recipe}
    run_key = sha256(json.dumps(lineage, sort_keys=True).encode()).hexdigest()[:20]
    run = args.cache.resolve() / "runs" / run_key
    if args.resume_run is not None:
        if not re.fullmatch(r"[a-f0-9]{20}", args.resume_run):
            parser.error("--resume-run requires a run ID")
        previous_run = run.parent / args.resume_run
        summaries = [p for p in previous_run.glob("summary-*.json") if p.stem.removeprefix("summary-").isdigit()]
        if not summaries:
            parser.error("--resume-run requires a previously completed prefix")
        previous = read_json(max(summaries, key=lambda p: int(p.stem.removeprefix("summary-"))))["lineage"]
        if any(previous[key] != lineage[key] for key in ("source_sha256", "cutoffs_sha256", "recipe")):
            parser.error("--resume-run does not match the dataset, cutoff or graph recipe")
        run_key, run = args.resume_run, previous_run
    objects = args.cache.resolve() / "objects" / recipe
    run.mkdir(parents=True, exist_ok=True)
    objects.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    reused = 0
    observed = []
    print(f"run={run_key} recipe={recipe} candidates={args.limit}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(collect, rank, candidate, owners, boundaries, run, objects, python, recipe)
                for rank, candidate in enumerate(candidates[:args.limit], 1)]
        for job in as_completed(jobs):
            record, cached = job.result()
            reused += cached
            observed.append(record)
            if not cached:
                print(f"{record['rank']:>4d}/{args.limit} {record['hackathon']} {record['status']} "
                      f"{record.get('exclusion_reason', '')}", flush=True)
    observed.sort(key=lambda row: row["rank"])
    duplicate_audit = apply_duplicates(observed)
    runtime = {"lineage": lineage, "workers": args.workers, "cache_hits": reused, "wall_seconds": time.perf_counter() - started,
               "resolved_duplicates": duplicate_audit}
    summary = summarize(observed, owners, labeled, runtime)
    atomic_json(run / f"manifest-{args.limit}.json", {"summary": summary, "rows": observed})
    atomic_json(run / f"summary-{args.limit}.json", summary)
    print(f"MANIFEST {run.relative_to(args.cache.resolve()).as_posix()}/manifest-{args.limit}.json", flush=True)
    print(f"SUMMARY public={summary['public_totals']} parsed={summary['parsed_graphs_totals']} "
          f"qualified={summary['qualified_totals']} retrospective={summary['retrospective_totals']} "
          f"cached={reused} wall_seconds={runtime['wall_seconds']:.2f}", flush=True)


if __name__ == "__main__":
    main()
