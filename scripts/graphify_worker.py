"""Run the pinned structural parser on staged files, with no target execution."""
from __future__ import annotations

import ast
from collections import Counter
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys

from graph_features import FEATURES, GRAPHIFY_VERSION, SUFFIXES, extract_graph_features, validate_graph

CST_PARSERS = {
    ".py": ("python", "language"), ".js": ("javascript", "language"), ".jsx": ("javascript", "language"),
    ".ts": ("typescript", "language_typescript"), ".tsx": ("typescript", "language_tsx"),
}


def guard_target(root: Path) -> None:
    def guard(event, args):
        if event in {"subprocess.Popen", "os.system", "os.posix_spawn", "os.spawn", "socket.connect",
                     "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"} or event.startswith(("os.exec", "os.startfile")):
            raise RuntimeError(f"Prohibited operation during static parsing: {event}")
        if event == "exec" and args and not args[0].co_filename.startswith("<"):
            source = Path(args[0].co_filename).resolve()
            if source.is_relative_to(root):
                raise RuntimeError("Execution of staged target source is prohibited")
    sys.addaudithook(guard)


def benign_module(suffix: str, payload: bytes, root_node) -> bool:
    if suffix == ".py":
        return all(isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass))
                   or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                       and isinstance(node.value.value, str)) for node in ast.parse(payload).body)
    for node in root_node.named_children:
        if node.type in {"comment", "hash_bang_line", "empty_statement", "import_statement"}:
            continue
        if (node.type == "export_statement" and node.child_by_field_name("declaration") is None
                and any(c.type in {"export_clause", "namespace_export"} for c in node.named_children)):
            continue
        return False
    return True


def check_cst(files: list[Path], root: Path, extraction: dict) -> tuple[int, list[str], set[str]]:
    from tree_sitter import Language, Parser

    parsers = {}
    counts = Counter(n.get("source_file") for n in extraction["nodes"])
    checked = 0
    benign = set()
    errors = []
    for path in files:
        suffix = path.suffix.lower()
        if suffix not in CST_PARSERS:
            continue
        key = CST_PARSERS[suffix]
        if key not in parsers:
            module, function = key
            parsers[key] = Parser(Language(getattr(import_module(f"tree_sitter_{module}"), function)()))
        payload = path.read_bytes()
        tree = parsers[key].parse(payload).root_node
        rel = path.relative_to(root).as_posix()
        checked += 1
        try:
            if tree.has_error:
                raise SyntaxError
            trivial = benign_module(suffix, payload, tree)
        except (SyntaxError, UnicodeError, ValueError):
            errors.append(rel)
        else:
            if payload.strip() and counts[rel] == 1 and trivial:
                benign.add(rel)
    return checked, errors, benign


def confirmed_warnings(log: str, benign: set[str]) -> int:
    match = re.fullmatch(r"\s*warning: (\d+) code file\(s\) yielded no symbols [^\n]+no symbols for: ([^\n]+)\s*", log)
    if not match:
        return 0
    names = match[2].split(", ")
    if len(set(names)) != len(names) or len(names) != int(match[1]) or not set(names) <= benign:
        return 0
    return len(names)


def main(root: Path, output: Path) -> None:
    os.environ["GRAPHIFY_BACKEND"] = "none"
    os.environ["GRAPHIFY_MAX_WORKERS"] = "1"
    guard_target(root)
    if version("graphifyy") != GRAPHIFY_VERSION:
        raise RuntimeError(f"Expected graphifyy=={GRAPHIFY_VERSION}")
    from graphify.build import build_from_json
    from graphify.export import to_json
    from graphify.extract import extract

    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)
    result = extract(files, root=root, cache_root=output / "parser-cache", parallel=False)
    graph_path = output / "graph.json"
    to_json(build_from_json(result, root=root, directed=True), {}, str(graph_path), force=True)
    sys.stderr.flush()
    log = output / "parser.log"
    features = extract_graph_features(graph_path, root, log)
    checked, errors, benign = check_cst(files, root, result)
    warnings = confirmed_warnings(log.read_text(encoding="utf-8"), benign)
    features.update(cst_checked_files=checked, cst_error_files=len(errors))
    if errors:
        (output / "cst_errors.json").write_text(json.dumps(errors, ensure_ascii=False), encoding="utf-8")
        features.update({key: None for key in FEATURES})
        features.update(usable_for_ml=False, exclusion_reason="syntax_cst_incomplete")
    elif (features["exclusion_reason"] == "parser_diagnostics_require_review" and checked == len(files)
          and warnings > 0 and warnings == features["files_without_symbols"]):
        review = {key: features[key] for key in ("graph_sha256", "source_tree_sha256", "parser_log_sha256", "graphify_version")}
        review.update(files_checked=checked, syntax_error_files=0, benign_symbol_free_files=warnings)
        review_path = output / "warning_review.json"
        review_path.write_text(json.dumps(review), encoding="utf-8")
        features = extract_graph_features(graph_path, root, log, review_path)
        features.update(cst_checked_files=checked, cst_error_files=0)
    nodes, edges = validate_graph(json.loads(graph_path.read_bytes()))
    features.update(graph_nodes=len(nodes), graph_edges=len(edges), graph_bytes=graph_path.stat().st_size)
    (output / "features.json").write_text(json.dumps(features, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(*(Path(p).resolve() for p in sys.argv[1:]))
