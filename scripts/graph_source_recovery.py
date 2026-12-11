"""Bounded source-only pilot for the first archive-cap candidate in each event."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha1, sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
import tarfile
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

from graph_corpus import atomic_json, checked_object, exceeds_windows_path, read_json, run_worker
from graph_corpus_inputs import (CONFIG_FILES, EXCLUDED, FILE_CAP, SOURCE_CAP, SOURCE_FILE_CAP, SUFFIXES,
                                 SHA, Excluded, github, stage_archive)


def selected_entries(tree: dict) -> list[dict]:
    if tree.get("truncated") is not False:
        raise Excluded("git_tree_truncated")
    entries = []
    for entry in tree["tree"]:
        name = PurePosixPath(entry["path"])
        if entry["type"] == "commit" or name.as_posix() == ".gitmodules":
            raise Excluded("archive_has_submodules")
        if entry["type"] == "tree" or any(part.casefold() in EXCLUDED for part in name.parts):
            continue
        if name.name not in CONFIG_FILES and (name.suffix.lower() not in SUFFIXES or name.name.endswith((".min.js", ".d.ts"))):
            continue
        if entry["type"] != "blob" or entry["mode"] not in {"100644", "100755"} or not SHA.fullmatch(entry["sha"]):
            raise Excluded("archive_nonregular_source")
        entries.append(entry)
    if not entries:
        raise Excluded("empty_source_inventory")
    if (len(entries) > SOURCE_FILE_CAP or sum(e["size"] for e in entries) > SOURCE_CAP
            or any(not 0 <= e["size"] <= FILE_CAP for e in entries)):
        raise Excluded("source_size_or_file_cap")
    return sorted(entries, key=lambda e: e["path"])


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise Excluded("unexpected_blob_redirect")


def verified_blob(repo: str, revision: str, entry: dict) -> bytes:
    request = Request(f"https://raw.githubusercontent.com/{repo}/{revision}/{quote(entry['path'], safe='/')}",
                      headers={"User-Agent": "hackathon-ml-research/Graphify"})
    try:
        with build_opener(NoRedirect).open(request, timeout=12) as result:
            data = result.read(entry["size"] + 1)
    except (OSError, URLError):
        raise Excluded("blob_transport_error", retryable=True) from None
    if len(data) != entry["size"] or sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != entry["sha"]:
        raise Excluded("git_blob_mismatch")
    return data


def recover(row: dict, objects: Path, python: Path, recipe: str) -> dict:
    slug, revision = row["resolved_repo"], row["sha"]
    identity = {"repo_id": row["repo_id"], "sha": revision, "recipe": recipe}
    target = objects / f"{row['repo_id']}-{revision}"
    if target.exists():
        result = checked_object(target, identity)
    else:
        tree = github(f"repos/{slug}/git/trees/{revision}", {"recursive": "1"})
        entries = selected_entries(tree)
        buf = BytesIO()
        with tarfile.open(fileobj=buf, mode="w:") as tar, ThreadPoolExecutor(max_workers=4) as pool:
            for entry, payload in zip(entries, pool.map(lambda e: verified_blob(slug, revision, e), entries), strict=True):
                file = tarfile.TarInfo("tree/" + entry["path"])
                file.size = len(payload)
                tar.addfile(file, BytesIO(payload))
        with TemporaryDirectory(prefix="tree-", dir=objects) as tmp:
            item = Path(tmp) / "o"
            item.mkdir()
            source = item / "source"
            if any(exceeds_windows_path(base / e["path"]) for base in (source, target / "source") for e in entries):
                raise Excluded("archive_windows_path_limit")
            counts = stage_archive(gzip.compress(buf.getvalue(), mtime=0), source)
            counts.pop("archive_sha256")
            counts.pop("archive_bytes")
            result = {**identity, **counts, **run_worker(python, item), "git_tree_sha": tree["sha"],
                      "verified_blobs": len(entries), "snapshot_transport": "verified_git_tree_blobs"}
            atomic_json(item / "result.json", result)
            item.rename(target)
    return {**row, **result, "status": "qualified" if result["usable_for_ml"] else "excluded",
            "object": target.name, "a2_previous_reason": "archive_compressed_cap"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--graphify-python", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new recovery output path")
    base = args.manifest.read_bytes()
    from json import loads
    manifest = loads(base)
    sample = {}
    for row in manifest["rows"]:
        if row.get("exclusion_reason") == "archive_compressed_cap":
            sample.setdefault(row["hackathon"], row)
    recipe = "tree-" + sha256((manifest["summary"]["lineage"]["recipe"] + sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()[:20]
    objects = args.cache.resolve() / "objects" / recipe
    objects.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for base_row in sorted(sample.values(), key=lambda row: row["rank"]):
        try:
            row = recover(base_row, objects, args.graphify_python.resolve(strict=True), recipe)
        except Excluded as error:
            row = {**base_row, "a2_recovery_failure": error.reason, "a2_recovery_retryable": error.retryable}
        rows.append(row)
        print(row["rank"], row["hackathon"], row["status"], row.get("a2_recovery_failure", row["exclusion_reason"]), flush=True)
        atomic_json(args.output, {"base_manifest_sha256": sha256(base).hexdigest(), "rows": rows})


if __name__ == "__main__":
    main()
