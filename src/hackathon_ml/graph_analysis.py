"""Проверка наблюдаемых символов и проекция частичных графов A3."""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from pathlib import PurePosixPath

from .graph_features import validate_graph
from .graph_syntax import Syntax, measure_syntax

DIGITS = re.compile(r"L([1-9]\d*)(?:-L[1-9]\d*)?\Z")


def line_count(payload: bytes) -> int:
    return payload.count(b"\n") + bool(payload and not payload.endswith(b"\n"))


def source_line(item: dict) -> int | None:
    match = DIGITS.fullmatch(str(item.get("source_location", "")))
    return int(match[1]) if match else None


def marked_symbol(node: dict) -> str | None:
    if node.get("_callable_class"):
        return "class"
    return "function" if node.get("_callable") else None


def simple_name(node: dict) -> str:
    name = node.get("label")
    return name.removesuffix("()").rsplit(".", 1)[-1] if isinstance(name, str) else ""


def index_export(payloads: dict[str, bytes], graph: dict) -> tuple[dict, dict, dict, set]:
    """Проверяет экспорт целиком, затем выделяет узлы из локального инвентаря."""
    nodes, edges = validate_graph(graph)
    graph_nodes = [n for n in nodes.values() if n.get("_origin") == "ast" and n.get("file_type") == "code"]
    unknown_paths = {
        n["source_file"] for n in graph_nodes if n.get("source_file") and n["source_file"] not in payloads
    }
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


def match_file(payload: bytes, syntax: Syntax, nodes: list[dict] | None, expected_imports: set) -> str:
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
    if any(
        not any(start <= line <= end and target == path for line, path in expected_imports)
        for start, end, target in syntax.local_imports
    ):
        return "partial_imports"
    if not actual and syntax.anonymous:
        return "verified_named_scope"
    return "verified" if actual else "verified_no_symbols"


def component_share(size: int, pairs: set[tuple[int, int]]) -> float:
    """Доля крупнейшей слабой компоненты; BFS имеет сложность O(V + E)."""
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
        file_rows.append(
            [
                PurePosixPath(path).suffix.lower(),
                len(payloads[path]),
                line_count(payloads[path]),
                symbols["function"],
                symbols["class"],
            ]
        )
    pairs = set()
    for path, i in indices.items():
        feasible = measured[path].local_imports
        for line, target in imports[path]:
            if target in indices and (
                complete or any(a <= line <= b and destination == target for a, b, destination in feasible)
            ):
                pairs.add((i, indices[target]))
    observed_calls = set()
    for a, b, lineno in calls:
        start, end = local[a]["source_file"], local[b]["source_file"]
        if (
            start in indices
            and end in indices
            and (complete or (lineno, simple_name(local[b])) in measured[start].calls)
        ):
            observed_calls.add((a, b))
    size = len(file_rows)
    functions = sum(row[3] for row in file_rows)
    imports_known = bool(pairs) or all(
        measured[p].state == "syntax_ok" and measured[p].imports == 0 for p in scope
    )
    calls_known = bool(observed_calls) or all(
        measured[p].state == "syntax_ok" and measured[p].call_count == 0 for p in scope
    )
    numbers = {
        "graph_functions_per_file": functions / size,
        "graph_classes_per_file": sum(row[4] for row in file_rows) / size,
        "graph_imports_per_file": len(pairs) / size if imports_known else None,
        "graph_calls_per_function": len(observed_calls) / functions if calls_known and functions else None,
        "graph_component_share": component_share(size, pairs) if imports_known else None,
    }
    return {
        "nodes": file_rows,
        "edges": sorted(pairs),
        "graph_features": numbers,
        "confirmed_import_pairs": len(pairs),
        "confirmed_call_pairs": len(observed_calls),
        "verified_symbol_nodes": sum(sum(row[3:]) for row in file_rows),
        "import_edges_known": imports_known,
        "call_edges_known": calls_known,
    }


def analyze(
    payloads: dict[str, bytes], graph: dict | None, *, full: bool = False, parsers: dict | None = None
) -> dict:
    """Разделяет независимую проверку синтаксиса и пригодность графовой проекции."""
    parsers = {} if parsers is None else parsers
    inventory = set(payloads)
    measured = {p: measure_syntax(p, payload, inventory, parsers) for p, payload in payloads.items()}
    local, by_file, imports, calls = index_export(payloads, graph) if graph is not None else (None,) * 4
    states = {
        p: match_file(
            payload,
            measured[p],
            None if by_file is None else by_file[p],
            set() if imports is None else imports[p],
        )
        for p, payload in payloads.items()
    }
    verified = {p for p, state in states.items() if state.startswith("verified")}
    independent = [value for value in measured.values() if value.state == "syntax_ok"]
    langs = Counter(PurePosixPath(p).suffix.lower() for p in payloads)
    size = len(independent)
    ast_values = {
        "syntax_functions_per_file": sum(
            sum(n for (k, _, _), n in s.declarations.items() if k == "function") for s in independent
        )
        / size
        if size
        else None,
        "syntax_classes_per_file": sum(
            sum(n for (k, _, _), n in s.declarations.items() if k == "class") for s in independent
        )
        / size
        if size
        else None,
        "syntax_calls_per_file": sum(s.call_count for s in independent) / size if size else None,
        "syntax_imports_per_file": sum(s.imports for s in independent) / size if size else None,
        "syntax_local_imports_per_file": sum(len(s.local_imports) for s in independent) / size
        if size
        else None,
    }
    details = []
    for path in sorted(inventory):
        symbols = Counter(marked_symbol(n) for n in by_file[path]) if by_file is not None else None
        details.append(
            {
                "path": path,
                "language": PurePosixPath(path).suffix.lower(),
                "bytes": len(payloads[path]),
                "syntax": measured[path].state,
                "state": states[path],
                "graph_file_present": bool(by_file[path]) if by_file is not None else None,
                "graph_symbols": symbols["function"] + symbols["class"] if symbols is not None else None,
                "syntax_named_symbols": sum(measured[path].declarations.values())
                if measured[path].state == "syntax_ok"
                else None,
                "syntax_anonymous": measured[path].anonymous if measured[path].state == "syntax_ok" else None,
                "relative_imports_resolved": len(measured[path].local_imports)
                if measured[path].state == "syntax_ok"
                else None,
                "relative_imports_unresolved": measured[path].unresolved_relative
                if measured[path].state == "syntax_ok"
                else None,
            }
        )
    scope = inventory if full else verified
    projected = (
        projection(payloads, measured, local, by_file, imports, calls, scope, full)
        if scope and graph is not None
        else None
    )
    bytes_total = sum(map(len, payloads.values()))
    bytes_verified = sum(len(payloads[p]) for p in verified)
    return {
        "category": "full" if full else "partial" if projected else "file_profile",
        "source_files": len(inventory),
        "source_bytes": bytes_total,
        "source_lines": sum(map(line_count, payloads.values())),
        "languages": dict(langs),
        "syntax_files": size,
        "syntax_error_files": sum(s.state == "syntax_error" for s in measured.values()),
        "graph_verified_files": len(verified),
        "graph_verified_bytes": bytes_verified,
        "file_coverage": len(verified) / len(inventory),
        "byte_coverage": bytes_verified / bytes_total if bytes_total else None,
        "graph_inventory_files": sum(d["graph_file_present"] is True for d in details)
        if by_file is not None
        else None,
        "graph_symbol_free_files": sum(d["graph_symbols"] == 0 for d in details)
        if by_file is not None
        else None,
        "unknown_or_excluded_files": len(inventory) - len(verified),
        "file_states": dict(Counter(states.values())),
        "syntax_features": ast_values,
        "projection": projected,
        "files": details,
    }


def eligible_at(profile: dict, threshold: int) -> bool:
    """Применяет совместный порог по числу файлов и байтам только к частичным графам."""
    if profile["category"] == "full":
        return True
    return (
        profile["category"] == "partial"
        and profile["graph_verified_files"] * 100 >= threshold * profile["source_files"]
        and profile["source_bytes"] > 0
        and profile["graph_verified_bytes"] * 100 >= threshold * profile["source_bytes"]
    )
