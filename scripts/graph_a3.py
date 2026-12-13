"""A3. Сбор оценок покрытия по сохранённому корпусу Graphify."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from time import perf_counter

from graph_a3_syntax import measure_syntax
from graph_corpus_inputs import FILE_CAP, SOURCE_CAP, SOURCE_FILE_CAP, utc
from graph_features import EXCLUDED, SUFFIXES, extract_graph_features, validate_graph

ROOT = Path(__file__).resolve().parents[1]
A1_SHA = "ef07d3e9a31ae5b5025b81b14dce94b659afe05e12070678bc8209017439736d"
A2_SHA = "0f6f3c600924b4dd98e5a342b3b74ba5c33184cf98e3a3e97826693a52aff8d2"
LOHO_SHA = "ce209bd06b2172aaa9f3e11052359665b13a4670a1d83d05dbe5961c5a537067"
THRESHOLDS = (80, 90, 95)
PRIMARY = 90
IDENTITY = (
    "rank", "project_id", "hackathon", "outcome", "repo_id", "sha", "cutoff",
    "committer_date", "repository_created_at", "historical_eligible", "repository_available",
)
HASH_KEYS = ("graph_sha256", "source_tree_sha256", "parser_log_sha256")
DIGITS = re.compile(r"L([1-9]\d*)(?:-L[1-9]\d*)?\Z")
RECIPE = re.compile(r"(?:tree-)?[0-9a-f]{20}")
OBJECT = re.compile(r"\d+-[0-9a-f]{40}")
LOCAL = ROOT / "data" / "graph_a3"
PUBLIC = ROOT / "results" / "graph_a3"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def load_manifests(cache):
    a1_path = cache / "runs/a8eb70d9ee8274190ffe/manifest-1695.json"
    a2_path = cache / "a2-v4/manifest.json"
    loho_path = cache / "a2-v4/loho-protocol.json"
    raw = [path.read_bytes() for path in (a1_path, a2_path, loho_path)]
    if tuple(map(sha, raw)) != (A1_SHA, A2_SHA, LOHO_SHA):
        raise ValueError("Используйте закреплённые манифесты A1 и A2-v4")
    a1, a2, loho = map(json.loads, raw)
    for first, last in zip(a1["rows"], a2["rows"], strict=True):
        if any(first.get(key) != last.get(key) for key in IDENTITY):
            raise ValueError("В A2 изменились идентичность или временные границы")
    return a1["rows"], a2["rows"], loho


def reparse(path):
    return path.is_symlink() or path.is_junction()


def read_inventory(source):
    """Читает только обычные файлы в пределах сохранённого инвентаря A1/A2."""
    payloads, outside = {}, 0
    size = 0
    if not source.is_dir() or reparse(source):
        raise ValueError("missing_source")
    for folder, dirs, filenames in os.walk(source, followlinks=False):
        for name in dirs + filenames:
            if reparse(Path(folder) / name):
                raise ValueError("unexpected_source_link")
        dirs[:] = [d for d in dirs if d not in EXCLUDED]
        for name in filenames:
            p = Path(folder) / name
            if (not p.is_file() or p.suffix.lower() not in SUFFIXES
                    or name.endswith((".min.js", ".d.ts"))):
                outside += 1
                continue
            with p.open("rb") as stream:
                payload = stream.read(FILE_CAP + 1)
            size += len(payload)
            if len(payload) > FILE_CAP or size > SOURCE_CAP or len(payloads) >= SOURCE_FILE_CAP:
                raise ValueError("source_budget")
            payloads[p.relative_to(source).as_posix()] = payload
    if not payloads:
        raise ValueError("missing_source")
    return payloads, outside


def source_digest(payloads):
    digest = hashlib.sha256()
    for path in sorted(payloads, key=PureWindowsPath):
        digest.update(path.encode() + b"\0")
        digest.update(hashlib.sha256(payloads[path]).digest())
    return digest.hexdigest()


def line_count(payload):
    return payload.count(b"\n") + bool(payload and not payload.endswith(b"\n"))


def source_line(item):
    match = DIGITS.fullmatch(str(item.get("source_location", "")))
    return int(match[1]) if match else None


def marked_symbol(node):
    if node.get("_callable_class"):
        return "class"
    return "function" if node.get("_callable") else None


def simple_name(node):
    name = node.get("label")
    return name.removesuffix("()").rsplit(".", 1)[-1] if isinstance(name, str) else ""


def index_export(payloads, graph):
    """Проверяет экспорт целиком, затем выделяет узлы из локального инвентаря."""
    nodes, edges = validate_graph(graph)
    graph_nodes = [n for n in nodes.values() if n.get("_origin") == "ast" and n.get("file_type") == "code"]
    unknown_paths = {n["source_file"] for n in graph_nodes if n.get("source_file") and n["source_file"] not in payloads}
    if unknown_paths:
        raise ValueError("graph_inventory_mismatch")
    local = {n["id"]: n for n in graph_nodes if n.get("source_file") in payloads}
    by_file = defaultdict(list)
    for node in local.values():
        by_file[node["source_file"]].append(node)
    file_lines = {name: line_count(data) for name, data in payloads.items()}
    imported, called = defaultdict(set), set()
    for edge in edges:
        if edge.get("_origin") != "ast":
            continue
        a, b = edge["source"], edge["target"]
        if a not in local or b not in local:
            continue
        origin, target = local[a]["source_file"], local[b]["source_file"]
        lineno = source_line(edge)
        if edge.get("source_file") != origin or lineno is None or lineno > file_lines[origin]:
            continue
        if edge.get("confidence") != "EXTRACTED" or edge.get("confidence_score") != 1:
            continue
        if edge["relation"] in {"imports", "imports_from"} and origin != target:
            imported[origin].add((lineno, target))
        if edge["relation"] == "calls" and marked_symbol(local[b]) == "function":
            called.add((a, b, lineno))
    return local, by_file, imported, called


def match_file(payload, syntax, nodes, expected_imports):
    """Проверяет наблюдаемые объявления и разрешимые относительные импорты."""
    if syntax.state != "syntax_ok":
        return syntax.state
    if nodes is None:
        return "unknown"
    actual = Counter((marked_symbol(n), source_line(n), simple_name(n)) for n in nodes if marked_symbol(n))
    if actual != syntax.declarations:
        return "partial_symbols"
    if not nodes and payload.strip() and (syntax.imports or syntax.call_count or syntax.anonymous):
        return "partial_missing_graph_file"
    if any(not any(start <= line <= end and target == path for line, path in expected_imports)
           for start, end, target in syntax.local_imports):
        return "partial_imports"
    if not actual and syntax.anonymous:
        return "verified_named_scope"
    return "verified" if actual else "verified_no_symbols"


def component_share(size, pairs):
    adjacency = defaultdict(set)
    for a, b in pairs:
        adjacency[a].add(b)
        adjacency[b].add(a)
    unseen, largest = set(range(size)), 0
    while unseen:
        queue, count = deque([unseen.pop()]), 0
        while queue:
            node = queue.popleft()
            count += 1
            added = adjacency[node] & unseen
            unseen.difference_update(added)
            queue.extend(added)
        largest = max(largest, count)
    return largest / size


def projection(payloads, measured, local, by_file, imports, calls, scope, complete):
    """Возвращает только наблюдаемые связи выбранной файловой проекции."""
    indices = {path: i for i, path in enumerate(sorted(scope))}
    file_rows = []
    for path in indices:
        symbols = Counter(marked_symbol(n) for n in by_file[path])
        file_rows.append([PurePosixPath(path).suffix.lower(), len(payloads[path]), line_count(payloads[path]),
                          symbols["function"], symbols["class"]])
    pairs = set()
    for path, i in indices.items():
        feasible = measured[path].local_imports
        for line, target in imports[path]:
            if target in indices and (complete or any(a <= line <= b and destination == target
                                                       for a, b, destination in feasible)):
                pairs.add((i, indices[target]))
    observed_calls = set()
    for a, b, lineno in calls:
        start, end = local[a]["source_file"], local[b]["source_file"]
        if start in indices and end in indices and (complete or (lineno, simple_name(local[b])) in measured[start].calls):
            observed_calls.add((a, b))
    size = len(file_rows)
    functions = sum(row[3] for row in file_rows)
    imports_known = bool(pairs) or all(measured[p].state == "syntax_ok" and measured[p].imports == 0 for p in scope)
    calls_known = bool(observed_calls) or all(measured[p].state == "syntax_ok" and measured[p].call_count == 0 for p in scope)
    numbers = {
        "graph_functions_per_file": functions / size,
        "graph_classes_per_file": sum(row[4] for row in file_rows) / size,
        "graph_imports_per_file": len(pairs) / size if imports_known else None,
        "graph_calls_per_function": len(observed_calls) / functions if calls_known and functions else None,
        "graph_component_share": component_share(size, pairs) if imports_known else None,
    }
    return {"nodes": file_rows, "edges": sorted(pairs), "graph_features": numbers,
            "confirmed_import_pairs": len(pairs), "confirmed_call_pairs": len(observed_calls),
            "verified_symbol_nodes": sum(sum(row[3:]) for row in file_rows),
            "import_edges_known": imports_known, "call_edges_known": calls_known}

def analyze(payloads, graph, *, full=False, parsers=None):
    """Разделяет независимую проверку синтаксиса и пригодность графовой проекции."""
    parsers = {} if parsers is None else parsers
    inventory = set(payloads)
    measured = {p: measure_syntax(p, payload, inventory, parsers) for p, payload in payloads.items()}
    local, by_file, imports, calls = index_export(payloads, graph) if graph is not None else (None,) * 4
    states = {p: match_file(payload, measured[p], None if by_file is None else by_file[p],
                            set() if imports is None else imports[p])
              for p, payload in payloads.items()}
    verified = {p for p, state in states.items() if state.startswith("verified")}
    independent = [value for value in measured.values() if value.state == "syntax_ok"]
    langs = Counter(PurePosixPath(p).suffix.lower() for p in payloads)
    size = len(independent)
    ast_values = {
        "syntax_functions_per_file": sum(sum(n for (k, _, _), n in s.declarations.items() if k == "function")
                                         for s in independent) / size if size else None,
        "syntax_classes_per_file": sum(sum(n for (k, _, _), n in s.declarations.items() if k == "class")
                                       for s in independent) / size if size else None,
        "syntax_calls_per_file": sum(s.call_count for s in independent) / size if size else None,
        "syntax_imports_per_file": sum(s.imports for s in independent) / size if size else None,
        "syntax_local_imports_per_file": sum(len(s.local_imports) for s in independent) / size if size else None,
    }
    details = []
    for path in sorted(inventory):
        symbols = Counter(marked_symbol(n) for n in by_file[path]) if by_file is not None else None
        details.append({
            "path": path, "language": PurePosixPath(path).suffix.lower(), "bytes": len(payloads[path]),
            "syntax": measured[path].state, "state": states[path], "graph_file_present": bool(by_file[path]) if by_file is not None else None,
            "graph_symbols": symbols["function"] + symbols["class"] if symbols is not None else None,
            "syntax_named_symbols": sum(measured[path].declarations.values()) if measured[path].state == "syntax_ok" else None,
            "syntax_anonymous": measured[path].anonymous if measured[path].state == "syntax_ok" else None,
            "relative_imports_resolved": len(measured[path].local_imports) if measured[path].state == "syntax_ok" else None,
            "relative_imports_unresolved": measured[path].unresolved_relative if measured[path].state == "syntax_ok" else None,
        })
    scope = inventory if full else verified
    projected = projection(payloads, measured, local, by_file, imports, calls, scope, full) if scope and graph is not None else None
    bytes_total = sum(map(len, payloads.values()))
    bytes_verified = sum(len(payloads[p]) for p in verified)
    return {
        "category": "full" if full else "partial" if projected else "file_profile",
        "source_files": len(inventory), "source_bytes": bytes_total,
        "source_lines": sum(map(line_count, payloads.values())), "languages": dict(langs),
        "syntax_files": size, "syntax_error_files": sum(s.state == "syntax_error" for s in measured.values()),
        "graph_verified_files": len(verified), "graph_verified_bytes": bytes_verified,
        "file_coverage": len(verified) / len(inventory),
        "byte_coverage": bytes_verified / bytes_total if bytes_total else None,
        "graph_inventory_files": sum(d["graph_file_present"] is True for d in details) if by_file is not None else None,
        "graph_symbol_free_files": sum(d["graph_symbols"] == 0 for d in details) if by_file is not None else None,
        "unknown_or_excluded_files": len(inventory) - len(verified),
        "file_states": dict(Counter(states.values())), "syntax_features": ast_values,
        "projection": projected, "files": details,
    }


def eligible_at(profile, threshold):
    """Применяет совместный порог по числу файлов и байтам только к частичным графам."""
    if profile["category"] == "full":
        return True
    return (profile["category"] == "partial" and profile["graph_verified_files"] * 100 >= threshold * profile["source_files"]
            and profile["source_bytes"] > 0 and profile["graph_verified_bytes"] * 100 >= threshold * profile["source_bytes"])


def verify_object(row, cache, parsers):
    if not row.get("object"):
        return {"category": "unavailable", "reason": row.get("exclusion_reason")}
    recipe, key = row["recipe"], row["object"]
    if not RECIPE.fullmatch(recipe) or not OBJECT.fullmatch(key):
        raise ValueError("invalid_object_reference")
    obj = cache / "objects" / recipe / key
    if any(reparse(p) for p in (obj, obj.parent, obj.parent.parent)):
        raise ValueError("unexpected_cache_link")
    record_path = obj / "result.json"
    if reparse(record_path):
        raise ValueError("unexpected_cache_link")
    record = read_json(record_path)
    if any(record.get(k) != row[k] for k in ("repo_id", "sha", "recipe")):
        raise ValueError("object_identity_mismatch")
    payloads, outside = read_inventory(obj / "source")
    graph_path, log_path = obj / "graph.json", obj / "parser.log"
    physical = {"source_present": True, "export_present": graph_path.is_file(), "log_present": log_path.is_file(),
                "outside_inventory_files": outside}
    expected = {key: row.get(key) for key in HASH_KEYS}
    if row.get("exclusion_reason") == "cache_artifact_mismatch":
        return {**physical, "category": "unavailable", "reason": "quarantined_a1_cache"}
    if (expected["source_tree_sha256"] != source_digest(payloads)
            or len(payloads) != row.get("staged_source_files") or any(record.get(k) != v for k, v in expected.items())):
        return {**physical, "category": "unavailable", "reason": "source_or_manifest_mismatch"}
    if reparse(graph_path) or reparse(log_path):
        raise ValueError("unexpected_cache_link")
    reason, graph = "", None
    if graph_path.is_file() and log_path.is_file():
        blob = graph_path.read_bytes()
        log = log_path.read_text(encoding="utf-8")
        if sha(blob) == expected["graph_sha256"] and sha(log.encode()) == expected["parser_log_sha256"]:
            try:
                graph = json.loads(blob)
                nodes, links = validate_graph(graph)
                if any(n.get("_origin") == "ast" and n.get("file_type") == "code" and n.get("source_file")
                       and n["source_file"] not in payloads for n in nodes.values()):
                    reason, graph = "graph_inventory_mismatch", None
            except (ValueError, RecursionError):
                reason, graph = "invalid_graph_schema", None
        else:
            reason = "graph_or_log_mismatch"
    else:
        reason = "missing_graph_or_log"
    full, certificate_valid = False, None
    if graph is not None and row["status"] == "qualified":
        certificate = (cache / "a2-v4" / "reviews" / f"{row['rank']:05}.json"
                       if row.get("a2_review_sha256") else obj / "warning_review.json")
        if row.get("a2_review_sha256"):
            certificate_valid = (certificate.is_file() and not reparse(certificate)
                                 and sha(certificate.read_bytes()) == row["a2_review_sha256"])
        try:
            if certificate_valid is False or reparse(certificate):
                raise ValueError("certificate_mismatch")
            check = extract_graph_features(graph_path, obj / "source", log_path,
                                           certificate if certificate.is_file() else None)
            full = check["usable_for_ml"] and all(check[k] == row[k] for k in HASH_KEYS)
        except (ValueError, KeyError, OSError):
            full = False
        if not full:
            reason, graph = "unverified_a2_object", None
    profile = analyze(payloads, graph, full=full, parsers=parsers)
    return {**physical, **profile, "source_verified": True, "graph_verified": graph is not None,
            "certificate_valid": certificate_valid, "reason": reason or row.get("exclusion_reason", "")}


def history_ok(row, duplicates):
    date = row["cutoff"]["cutoff_utc"]
    return (row.get("historical_eligible") and row.get("repository_available") and not row.get("strict_eligible")
            and not row.get("github_fork") and not row.get("duplicate_conflicts")
            and date and utc(row["committer_date"]) <= utc(date) and utc(row["repository_created_at"]) <= utc(date)
            and all(row.get(key) and duplicates[key][row[key]] == 1 for key in ("repo_id", "sha", "source_tree_sha256")))


def public_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write("\n")


def study_rows(rows, cache):
    parsers, result = {}, []
    duplicates = {k: Counter(r[k] for r in rows if r.get(k)) for k in ("repo_id", "sha", "source_tree_sha256")}
    for row in rows:
        try:
            summary = verify_object(row, cache, parsers)
        except (OSError, ValueError, RecursionError) as error:
            reason = str(error) if isinstance(error, ValueError) and str(error).isascii() and str(error).isidentifier() else "unreadable_cache"
            summary = {"category": "unavailable", "reason": reason}
        history = bool(history_ok(row, duplicates))
        result.append({**summary, "project_id": row["project_id"], "rank": row["rank"], "event": row["hackathon"],
                       "outcome": row["outcome"], "public_repository": row["repository_available"],
                       "historical_identity": history, "a2_full": row["status"] == "qualified",
                       "a2_retrospective": row["retrospective_eligible"],
                       "admit": {str(t): bool(history and eligible_at(summary, t)) for t in THRESHOLDS}})
        if len(result) % 100 == 0:
            print(f"Проверено {len(result)} / {len(rows)} кандидатов", flush=True)
    return result

def availability(rows, loho):
    coverage = []
    for event in sorted(loho["coverage"]):
        for outcome in ("winner", "non_winner"):
            group = [r for r in rows if r["event"] == event and r["outcome"] == outcome]
            coverage.append({
                "event": event, "outcome": outcome, "candidates": len(group),
                "repository_available": sum(r["public_repository"] for r in group),
                "source_present": sum(bool(r.get("source_present")) for r in group),
                "source_verified": sum(bool(r.get("source_verified")) for r in group),
                "export_present": sum(bool(r.get("export_present")) for r in group),
                "export_verified": sum(bool(r.get("graph_verified")) for r in group),
                "a2_retrospective": sum(r["a2_retrospective"] for r in group),
                **{category: sum(r["category"] == category for r in group)
                   for category in ("full", "partial", "file_profile", "unavailable")},
                **{f"admitted_{t}": sum(r["admit"][str(t)] for r in group) for t in THRESHOLDS},
            })
    return coverage


def publish_engineering(out, rows, loho, duration):
    public_csv(out / "coverage.csv", availability(rows, loho))
    public_csv(out / "thresholds.csv", [
        {"threshold_pct": t, "full": sum(r["category"] == "full" and r["admit"][str(t)] for r in rows),
         "partial": sum(r["category"] == "partial" and r["admit"][str(t)] for r in rows),
         "technical_eligible": sum(eligible_at(r, t) for r in rows),
         "retrospective_eligible": sum(r["admit"][str(t)] for r in rows)}
        for t in THRESHOLDS
    ])
    counts = Counter((lang, detail["state"], r["admit"][str(PRIMARY)])
                     for r in rows for detail in r.get("files", []) for lang in (detail["language"],))
    public_csv(out / "file_states.csv", [
        {"language": language, "file_state": state, "admitted": admitted, "files": n}
        for (language, state, admitted), n in sorted(counts.items())
    ])
    public_csv(out / "limitations.csv", [
        {"category": category, "reason": reason, "projects": total}
        for (category, reason), total in sorted(Counter((r["category"], r["reason"]) for r in rows).items())
    ])
    write_json(out / "engineering.json", {
        "a1_sha256": A1_SHA, "a2_sha256": A2_SHA, "loho_sha256": LOHO_SHA, "primary_threshold_pct": PRIMARY,
        "duration_seconds": duration, "source_files": sum(r.get("source_files", 0) for r in rows),
        "source_bytes": sum(r.get("source_bytes", 0) for r in rows),
        "syntax_files": sum(r.get("syntax_files", 0) for r in rows),
        "verified_graph_files": sum(r.get("graph_verified_files", 0) for r in rows),
        "verified_a2_certificates": sum(r.get("certificate_valid") is True for r in rows),
    })


def withheld_export(graph, withheld):
    keep = [n for n in graph["nodes"] if n.get("source_file") not in withheld]
    ids = {n["id"] for n in keep}
    return {**graph, "nodes": keep,
            "links": [e for e in graph["links"] if e["source"] in ids and e["target"] in ids]}


def pilot(rows, cache, out):
    groups = defaultdict(list)
    for row in rows:
        if row.get("object") and row.get("graph_sha256"):
            groups[row["exclusion_reason"] or "a2_full"].append(row)
    samples = [r for key in sorted(groups)
               for r in sorted(groups[key], key=lambda r: sha(f"a3-pilot:{r['rank']}".encode()))[:8]]
    checked = study_rows(samples, cache)
    by_rank = {p["rank"]: p for p in checked}
    measures = []
    parsers = {}
    for row in groups["a2_full"]:
        if row["rank"] not in by_rank:
            continue
        obj = cache / "objects" / row["recipe"] / row["object"]
        raw = read_json(obj / "graph.json")
        payloads, _ = read_inventory(obj / "source")
        observed = analyze(payloads, raw, parsers=parsers)
        one_or_more = {file["path"] for file in observed["files"]
                       if file["state"].startswith("verified") and file["syntax_named_symbols"]}
        if not one_or_more:
            continue
        order = sorted(one_or_more, key=lambda p: sha(f"a3-ablation:{row['rank']}:{p}".encode()))
        for reduction in (10, 20):
            k = min(len(order), max(1, (len(payloads) * reduction + 99) // 100))
            degraded = analyze(payloads, withheld_export(raw, set(order[:k])), parsers=parsers)
            if degraded["graph_verified_files"] > observed["graph_verified_files"] - k:
                raise ValueError("Исчезновение подтверждённых объявлений должно снижать покрытие")
            one = {"target_pct": reduction, "omitted_files": k, "files": len(payloads),
                   "file_coverage_before": observed["file_coverage"], "file_coverage_after": degraded["file_coverage"],
                   "byte_coverage_before": observed["byte_coverage"], "byte_coverage_after": degraded["byte_coverage"]}
            for name in ("graph_functions_per_file", "graph_imports_per_file", "graph_component_share"):
                one[name + "_before"] = (observed["projection"] or {}).get("graph_features", {}).get(name)
                one[name + "_after"] = (degraded["projection"] or {}).get("graph_features", {}).get(name)
            measures.append(one)
    write_json(out / "pilot-local.json", checked)
    if measures:
        public_csv(out / "omission_pilot.csv", measures)
    public_csv(out / "audit_pilot.csv", [
        {"a2_status": reason, "sampled": len(sub), "full": sum(p["category"] == "full" for p in sub),
         "partial": sum(p["category"] == "partial" for p in sub),
         "syntax_errors": sum(p.get("syntax_error_files", 0) for p in sub),
         "verified_files": sum(p.get("graph_verified_files", 0) for p in sub),
         "source_files": sum(p.get("source_files", 0) for p in sub)}
        for reason in sorted({p["reason"] for p in checked})
        for sub in [[p for p in checked if p["reason"] == reason]]
    ])
    print(f"Пилот: {len(checked)} проектов, {len(measures)} искажений экспортов", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cache = args.cache.resolve()
    out = args.out.resolve()
    if not out.is_relative_to(LOCAL.resolve()):
        parser.error("Локальная диагностика должна оставаться внутри data/graph_a3/")
    from graphify_worker import guard_target
    guard_target(cache)
    _, rows, loho = load_manifests(cache)
    out.mkdir(parents=True)
    if args.pilot:
        pilot(rows, cache, out)
        return
    start = perf_counter()
    analyzed = study_rows(rows, cache)
    duration = perf_counter() - start
    publish_engineering(out, analyzed, loho, duration)
    write_json(out / "manifest.json", {"protocol": "a3-independent-named-syntax-v1", "threshold": PRIMARY,
                                       "a2_sha256": A2_SHA, "rows": analyzed})
    print(f"A3: обработано {len(analyzed)} объектов-кандидатов за {duration:.1f} с", flush=True)


if __name__ == "__main__":
    main()

