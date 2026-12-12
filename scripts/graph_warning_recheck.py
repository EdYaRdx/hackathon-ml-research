"""A2: qualify only fully evidenced, structurally neutral no-symbol warnings."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
from tempfile import NamedTemporaryFile
import warnings

from graph_features import EXCLUDED, FEATURES, SUFFIXES, extract_graph_features, validate_graph
from graphify_worker import CST_PARSERS, benign_module, confirmed_warnings

RULE = "a2-v3-literal-modules-and-matched-imports"
HASH_KEYS = ("graph_sha256", "source_tree_sha256", "parser_log_sha256")


def _python_literal(node) -> bool:
    if isinstance(node, ast.Constant):
        return type(node.value) in {str, bytes, int, float, complex, bool, type(None)}
    if isinstance(node, (ast.List, ast.Tuple)):
        return all(_python_literal(value) for value in node.elts)
    if isinstance(node, ast.Dict):
        return all(isinstance(key, ast.Constant) and _python_literal(key) and _python_literal(value)
                   for key, value in zip(node.keys, node.values, strict=True))
    return False


def _js_literal(node) -> bool:
    if node is None:
        return False
    if node.type in {"number", "string", "true", "false", "null"}:
        return True
    if node.type == "array":
        return all(c.type == "comment" or _js_literal(c) for c in node.named_children)
    if node.type == "object":
        return all(c.type == "comment" or (c.type == "pair"
                   and (key := c.child_by_field_name("key")) is not None
                   and key.type in {"property_identifier", "number", "string"}
                   and _js_literal(c.child_by_field_name("value"))) for c in node.named_children)
    return False


def _js_const(node) -> bool:
    return (node is not None and node.type == "lexical_declaration" and node.children[0].type == "const"
            and all(c.type == "comment" or (c.type == "variable_declarator"
                    and (name := c.child_by_field_name("name")) is not None and name.type == "identifier"
                    and _js_literal(c.child_by_field_name("value"))) for c in node.named_children))


def literal_module(suffix: str, payload: bytes, root) -> bool:
    """Prove structural neutrality, not that running a module would have no effects."""
    if root.has_error:
        return False
    if suffix == ".py":
        for statement in ast.parse(payload).body:
            if isinstance(statement, (ast.Import, ast.ImportFrom, ast.Pass)):
                continue
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
                continue
            if (isinstance(statement, ast.Assign) and all(isinstance(t, ast.Name) for t in statement.targets)
                    and _python_literal(statement.value)):
                continue
            return False
        return True
    for node in root.named_children:
        if node.type in {"comment", "hash_bang_line", "empty_statement", "import_statement"} or _js_const(node):
            continue
        if node.type == "export_statement":
            declaration = node.child_by_field_name("declaration")
            if _js_const(declaration):
                continue
            if declaration is None and any(c.type in {"export_clause", "namespace_export"} for c in node.named_children):
                continue
            if declaration is None and any(c.type == "default" for c in node.children) and _js_literal(node.child_by_field_name("value")):
                continue
        return False
    return True


def _known_target(paths: set[str], inventory: set[str]) -> tuple[str, ...]:
    matches = paths & inventory
    return tuple(matches) if len(matches) == 1 else ()


def _imports(suffix: str, payload: bytes, root, rel: str, inventory: set[str]):
    """Return each import span and its uniquely identified target, if relative."""
    parent = PurePosixPath(rel).parent
    if suffix == ".py":
        for node in ast.parse(payload).body:
            if isinstance(node, ast.Import):
                for _ in node.names:
                    yield node.lineno, node.end_lineno, None
            elif isinstance(node, ast.ImportFrom) and (node.level or node.module != "__future__"):
                base = parent
                for _ in range(node.level - 1):
                    base = base / ".."
                if not node.level:
                    yield node.lineno, node.end_lineno, None
                else:
                    names = [node.module] if node.module else [alias.name for alias in node.names]
                    for name in names:
                        stem = posixpath.normpath(str(base.joinpath(*name.split("."))))
                        target = _known_target({stem + ".py", stem + "/__init__.py"}, inventory)
                        yield node.lineno, node.end_lineno, target
    else:
        for node in root.named_children:
            if node.type not in {"import_statement", "export_statement"}:
                continue
            source = node.child_by_field_name("source")
            if source is None:
                continue
            name = source.text[1:-1].decode("utf-8")
            target = None
            if name in {".", ".."} or name.startswith(("./", "../")):
                stem = posixpath.normpath(posixpath.join(str(parent), name))
                extensions = (".js", ".jsx", ".ts", ".tsx")
                paths = ({stem} if PurePosixPath(stem).suffix else
                         {stem, *(stem + ext for ext in extensions), *(stem + "/index" + ext for ext in extensions)})
                target = _known_target(paths, inventory)
            yield node.start_point.row + 1, node.end_point.row + 1, target


def _imports_retained(declarations, outgoing) -> bool:
    available = sorted(outgoing)
    for first, last, target in sorted(declarations, key=lambda record: record[2] is None):
        match = next((edge for edge in available if first <= edge[0] <= last
                      and (target is None or edge[1] in target)), None)
        if match is None:
            return False
        available.remove(match)
    return True


def _inventory(source: Path) -> list[Path]:
    return sorted(p for p in source.rglob("*") if p.is_file() and not p.is_symlink() and p.suffix.lower() in SUFFIXES
                  and not p.name.endswith((".min.js", ".d.ts")) and not EXCLUDED.intersection(p.relative_to(source).parts))


def review_object(obj: Path, row: dict, certificate: Path) -> tuple[dict | None, str]:
    from tree_sitter import Language, Parser

    graph, source, log = obj / "graph.json", obj / "source", obj / "parser.log"
    text = log.read_text(encoding="utf-8")
    # The log must enumerate all warning paths, once, and contain nothing else.
    shown = set(text.partition("no symbols for: ")[2].strip().split(", "))
    if not confirmed_warnings(text, shown):
        return None, "warnings_not_fully_enumerated"
    if row.get("cst_error_files", 0):
        return None, "independent_syntax_error"
    if "cst_checked_files" in row and row["cst_checked_files"] != row.get("observed_source_files"):
        return None, "missing_independent_language_coverage"
    inventory = _inventory(source)
    if any(p.suffix.lower() not in CST_PARSERS for p in inventory):
        return None, "missing_independent_language_coverage"
    inventory_names = {p.relative_to(source).as_posix() for p in inventory}
    syntax_attested = (row.get("cst_checked_files") == len(inventory) and row.get("cst_error_files") == 0)
    nodes, edges = validate_graph(json.loads(graph.read_bytes()))
    symbols = defaultdict(list)
    for node in nodes.values():
        if node.get("_origin") == "ast" and node.get("file_type") == "code":
            symbols[node.get("source_file")].append(node)
    outgoing = defaultdict(set)
    for edge in edges:
        if edge.get("_origin") != "ast" or edge["relation"] not in {"imports", "imports_from"}:
            continue
        start = nodes[edge["source"]].get("source_file")
        if start not in shown or edge.get("source_file") != start:
            continue
        location = re.match(r"L([1-9]\d*)", str(edge.get("source_location", "")))
        if location:
            target = nodes[edge["target"]]
            local = target.get("source_file") if target.get("_origin") == "ast" and target.get("file_type") == "code" else None
            outgoing[start].add((int(location[1]), local or "", edge["target"]))
    parsers, categories = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        for p in inventory:
            rel = p.relative_to(source).as_posix()
            if syntax_attested and rel not in shown:
                # The inventory digest is rechecked below before accepting any proof.
                continue
            suffix = p.suffix.lower()
            if suffix not in parsers:
                module, fn = CST_PARSERS[suffix]
                parsers[suffix] = Parser(Language(getattr(import_module(f"tree_sitter_{module}"), fn)()))
            payload = p.read_bytes()
            cst = parsers[suffix].parse(payload).root_node
            try:
                if cst.has_error:
                    return None, "independent_syntax_error"
                if suffix == ".py" and rel not in shown:
                    ast.parse(payload)
                if rel in shown:
                    local = symbols[rel]
                    if (len(local) != 1 or local[0].get("_callable") or local[0].get("_callable_class")
                            or not literal_module(suffix, payload, cst)):
                        return None, "executable_or_unproven_module"
                    # A clean literal module can still carry graph-relevant imports.
                    # Fail closed if their extraction is not evidenced at the declaration.
                    if not _imports_retained(_imports(suffix, payload, cst, rel, inventory_names), outgoing[rel]):
                        return None, "import_not_evidenced"
                    categories[rel] = "previous_trivial" if benign_module(suffix, payload, cst) else "literal_declarations"
            except (SyntaxError, SyntaxWarning, UnicodeError, ValueError):
                return None, "independent_syntax_error"
    if set(categories) != shown:
        return None, "unmatched_warning_path"
    diagnostic = extract_graph_features(graph, source, log)
    if any(diagnostic.get(k) != row.get(k) for k in HASH_KEYS):
        return None, "input_hash_mismatch"
    if diagnostic["exclusion_reason"] != "parser_diagnostics_require_review" or diagnostic["syntax_error_files"]:
        return None, "other_diagnostic"
    proof = {**{k: diagnostic[k] for k in (*HASH_KEYS, "graphify_version")}, "files_checked": len(inventory),
             "syntax_error_files": 0, "benign_symbol_free_files": len(categories), "rule": RULE, "paths": categories}
    certificate.write_text(json.dumps(proof, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    qualified = extract_graph_features(graph, source, log, certificate)
    if not qualified["usable_for_ml"]:
        return None, qualified["exclusion_reason"]
    return {**qualified, "cst_checked_files": len(inventory), "cst_error_files": 0,
            "a2_review_sha256": sha256(certificate.read_bytes()).hexdigest()}, "qualified"


def summarize(base: dict, rows: list[dict]) -> dict:
    by_event = {e: {k: v for k, v in counts.items() if not k.startswith(("qualified", "retrospective", "parsed_graphs"))}
                for e, counts in base["by_event"].items()}
    exclusions = Counter()
    for row in rows:
        counts = by_event[row["hackathon"]]
        if row.get("exclusion_reason"):
            exclusions[row["exclusion_reason"]] += 1
        for key, present in (("parsed_graphs", bool(row.get("graph_sha256"))), ("qualified", row["status"] == "qualified"),
                             ("retrospective", row["retrospective_eligible"])):
            if present:
                for field in (key, f"{key}_{row['outcome']}"):
                    counts[field] = counts.get(field, 0) + 1
    return {**base, "by_event": by_event, "exclusions": dict(sorted(exclusions.items())),
            **{f"{key}_totals": sum(c.get(key, 0) for c in by_event.values())
               for key in ("parsed_graphs", "qualified", "retrospective")},
            "eligible_events": [e for e, c in sorted(by_event.items()) if c.get("retrospective", 0) >= 20
                                and c.get("retrospective_winner", 0) >= 5 and c.get("retrospective_non_winner", 0) >= 5]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--recovery", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "manifest.json"
    if output.exists():
        p.error("Use a new A2 output directory")
    certificates = args.output / "reviews"
    certificates.mkdir(exist_ok=True)
    raw = args.manifest.read_bytes()
    base, base_hash = json.loads(raw), sha256(raw).hexdigest()
    scripts = Path(__file__).resolve().parent
    inputs = (Path(__file__), scripts / "graphify_worker.py", scripts / "graph_features.py",
              scripts.parent / "requirements-graphify.txt")
    recipe = {path.name: sha256(path.read_bytes()).hexdigest() for path in inputs}
    recovery_hash = None
    recoveries = {}
    if args.recovery:
        recovery_raw = args.recovery.read_bytes()
        recovery_hash = sha256(recovery_raw).hexdigest()
        recovered = json.loads(recovery_raw)
        if recovered["base_manifest_sha256"] != base_hash:
            p.error("Recovery was built for a different manifest")
        recoveries = {r["rank"]: r for r in recovered["rows"]}
        expected = {}
        for row in base["rows"]:
            if row.get("exclusion_reason") == "archive_compressed_cap":
                expected.setdefault(row["hackathon"], row["rank"])
        if set(recoveries) != set(expected.values()) or len(recovered["rows"]) != len(recoveries):
            p.error("Recovery must contain the complete, unique first archive-cap sample")
    rows, audit = [], Counter()
    for original in base["rows"]:
        row = dict(recoveries.get(original["rank"], original))
        frozen = ("rank", "project_id", "outcome", "hackathon", "sha", "repo_id", "resolved_repo", "cutoff",
                  "author_date", "committer_date", "repository_created_at", "historical_eligible", "historical_commit_found",
                  "public_by_cutoff", "availability_evidence", "strict_eligible", "repository_available")
        if any(row.get(key) != original.get(key) for key in frozen):
            raise ValueError("Recovery changed a frozen candidate or temporal evidence")
        if row.get("exclusion_reason") == "parser_diagnostics_require_review":
            obj = args.cache / "objects" / row["recipe"] / row["object"]
            certificate = certificates / f"{row['rank']:05d}.json"
            new, reason = review_object(obj, row, certificate)
            audit[reason] += 1
            if sum(audit.values()) % 100 == 0:
                print("AUDIT", sum(audit.values()), flush=True)
            if new is not None:
                row.update(new, status="qualified", a2_previous_reason=row.get("a2_previous_reason", row["exclusion_reason"]))
        rows.append(row)
    for key in ("repo_id", "sha", "source_tree_sha256"):
        keys = Counter(r[key] for r in rows if r.get(key))
        for row in rows:
            if row["status"] == "qualified" and row.get(key) and keys[row[key]] > 1:
                row.update({name: None for name in FEATURES}, status="excluded", usable_for_ml=False,
                           exclusion_reason=f"duplicate_{key}")
    for row in rows:
        row["retrospective_eligible"] = bool(row["status"] == "qualified" and row["historical_eligible"])
    summary = summarize(base["summary"], rows)
    if any(sha256(path.read_bytes()).hexdigest() != recipe[path.name] for path in inputs):
        raise RuntimeError("Review implementation changed while building the manifest")
    summary["a2"] = {"rule": RULE, "base_manifest_sha256": base_hash, "recipe_sha256": recipe,
                     "warning_audit": dict(audit), "recovery_attempts": len(recoveries), "recovery_sha256": recovery_hash}
    for filename, doc in (("summary.json", summary), ("manifest.json", {"summary": summary, "rows": rows})):
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output, delete=False) as report:
            json.dump(doc, report, ensure_ascii=False, indent=2)
        Path(report.name).replace(args.output / filename)
    print("A2", summary["a2"], summary["qualified_totals"], summary["retrospective_totals"], summary["eligible_events"], flush=True)


if __name__ == "__main__":
    main()
