"""Шесть структурных признаков из graph.json Graphify 0.9.129, без запуска Graphify."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import re

GRAPHIFY_VERSION = "0.9.129"
GRAPH_SCHEMA_VERSION = 1
FEATURES = ("source_files", "functions_per_file", "classes_per_file", "imports_per_file",
            "calls_per_function", "largest_import_component_share")
SUFFIXES = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".java", ".rs", ".c", ".cpp",
            ".h", ".cs", ".rb", ".php", ".kt", ".swift", ".vue"}
EXCLUDED = {"node_modules", "vendor", ".git", ".venv", "venv", "dist", "build", ".next",
            "target", "__pycache__", "coverage", "third_party", "third-party", "site-packages"}


def validate_graph(graph: dict) -> tuple[dict, list[dict]]:
    """Проверяет версию, направленность, уникальность ID и концы связей."""
    if not isinstance(graph, dict) or not isinstance(graph.get("graph"), dict):
        raise ValueError("Граф и его metadata должны быть JSON-объектами")
    metadata = graph.get("graph", {})
    if (type(metadata.get("schema_version")) is not int or metadata["schema_version"] != GRAPH_SCHEMA_VERSION
            or metadata.get("graphify_version") != GRAPHIFY_VERSION):
        raise ValueError("Нужен graph.json schema_version=1, graphify_version=0.9.129")
    if graph.get("directed") is not True:
        raise ValueError("Для этого сценария нужен экспорт directed=True, как в пилоте")
    nodes, links = graph.get("nodes"), graph.get("links")
    if not isinstance(nodes, list) or not isinstance(links, list):
        raise ValueError("Ожидались массивы nodes и links")
    index = {}
    for node in nodes:
        if not isinstance(node, dict) or not isinstance(node.get("id"), str) or not node["id"] or node["id"] in index:
            raise ValueError("ID узлов должны быть уникальными непустыми строками")
        for flag in ["_callable", "_callable_class"]:
            if flag in node and not isinstance(node[flag], bool):
                raise ValueError(f"{flag} должен быть bool")
        if node.get("source_file") is not None and not isinstance(node["source_file"], str):
            raise ValueError("source_file должен быть строкой или null")
        index[node["id"]] = node
    for edge in links:
        if (not isinstance(edge, dict) or not isinstance(edge.get("source"), str)
                or not isinstance(edge.get("target"), str) or edge["source"] not in index
                or edge["target"] not in index or not isinstance(edge.get("relation"), str)):
            raise ValueError("Связь должна иметь существующие концы и строковый relation")
    return index, links


def extract_graph_features(
    graph_path: Path, source_root: Path | None, parser_log: Path | None,
    warning_review: Path | None = None,
) -> dict:
    """Возвращает признаки и диагностику, сохраняя неизвестное как None.

    usable_for_ml — только формальный фильтр разбора; историческую
    допустимость snapshot и репрезентативность выборки он не проверяет.
    """
    result = {name: None for name in FEATURES}
    result.update(graph_available=graph_path.is_file(), usable_for_ml=False, exclusion_reason="missing_graph")
    if not graph_path.is_file():
        return result
    raw = graph_path.read_bytes()
    index, links = validate_graph(json.loads(raw))
    result.update(graphify_version=GRAPHIFY_VERSION, graph_schema_version=GRAPH_SCHEMA_VERSION,
                  graph_sha256=hashlib.sha256(raw).hexdigest())
    if source_root is None or not source_root.is_dir() or parser_log is None or not parser_log.is_file():
        result["exclusion_reason"] = "missing_inventory_or_parser_log"
        return result
    # В графе нет полного списка входных файлов: пустые/неразобранные файлы
    # нельзя исключать из знаменателя. Используем зафиксированный исходный snapshot.
    files = sorted(p for p in source_root.rglob("*") if p.is_file() and not p.is_symlink()
                   and p.suffix.lower() in SUFFIXES and not p.name.endswith((".min.js", ".d.ts"))
                   and not EXCLUDED.intersection(p.relative_to(source_root).parts))
    inventory = {p.relative_to(source_root).as_posix() for p in files}
    if not inventory:
        result["exclusion_reason"] = "empty_source_inventory"
        return result
    source_hash = hashlib.sha256()
    nonempty_files = set()
    for path in files:
        content = path.read_bytes()
        source_hash.update(path.relative_to(source_root).as_posix().encode() + b"\0")
        source_hash.update(hashlib.sha256(content).digest())
        if content.strip():
            nonempty_files.add(path.relative_to(source_root).as_posix())
    log = parser_log.read_text(encoding="utf-8")
    no_symbols = re.findall(r"(\d+) code file\(s\) yielded no symbols", log)
    syntax_errors = re.findall(r"(\d+) file\(s\) had syntax errors", log)
    result.update(observed_source_files=len(files), source_tree_sha256=source_hash.hexdigest(),
                  parser_log_sha256=hashlib.sha256(log.encode()).hexdigest(),
                  files_without_symbols=sum(map(int, no_symbols)), syntax_error_files=sum(map(int, syntax_errors)),
                  parser_log_nonempty=bool(log.strip()))
    review = None
    if warning_review is not None:
        review = json.loads(warning_review.read_text(encoding="utf-8"))
        expected = {key: result[key] for key in ["graph_sha256", "source_tree_sha256", "parser_log_sha256"]}
        expected.update(graphify_version=GRAPHIFY_VERSION, files_checked=len(files))
        if not isinstance(review, dict) or any(review.get(k) != v for k, v in expected.items()):
            raise ValueError("Проверка предупреждений не соответствует графу, исходникам или логу")
        if type(review.get("syntax_error_files")) is not int or review["syntax_error_files"] < 0:
            raise ValueError("В проверке нужно целое неотрицательное syntax_error_files")
        result.update(warning_review_verified=True, review_syntax_error_files=review["syntax_error_files"])
    # Ошибку синтаксического разбора нельзя отменить хорошими ML-метриками.
    if result["syntax_error_files"] or review is not None and review["syntax_error_files"]:
        result["exclusion_reason"] = "syntax_parse_incomplete"
        return result
    # No-symbols бывает у корректного bootstrap/config или пакета с re-export.
    # Пропускаем только этот известный тип и только после привязанной к входам
    # отдельной проверки всех файлов, не использующей ML; произвольный stderr остаётся блокирующим.
    lines = [line for line in log.splitlines() if line.strip()]
    neutral_only = bool(lines) and all(re.match(r"^\s*warning: \d+ code file\(s\) yielded no symbols ", line) for line in lines)
    benign_review = (review is not None and type(review.get("benign_symbol_free_files")) is int
                     and review["benign_symbol_free_files"] == result["files_without_symbols"])
    if lines and not (neutral_only and benign_review):
        result["exclusion_reason"] = "parser_diagnostics_require_review"
        return result
    result["symbol_free_warning_reviewed"] = bool(lines)
    local = {key: n for key, n in index.items() if n.get("_origin") == "ast"
             and n.get("file_type") == "code" and n.get("source_file") in inventory}
    graph_files = {n["source_file"] for n in index.values() if n.get("_origin") == "ast"
                   and n.get("file_type") == "code" and n.get("source_file")}
    if graph_files - inventory or nonempty_files - graph_files:
        result["exclusion_reason"] = "graph_source_inventory_mismatch"
        return result
    callable_count = sum(n.get("_callable", False) and not n.get("_callable_class", False) for n in local.values())
    class_count = sum(n.get("_callable_class", False) for n in local.values())
    if not local or not callable_count:
        result["exclusion_reason"] = "no_local_callable_denominator"
        return result
    imports, calls = set(), set()
    for edge in links:
        a, b = edge["source"], edge["target"]
        if edge.get("_origin") != "ast" or a not in local or b not in local:
            continue
        first, second = local[a]["source_file"], local[b]["source_file"]
        if edge["relation"] in {"imports", "imports_from"} and first != second:
            imports.add((first, second))
        if edge["relation"] == "calls":
            calls.add((a, b))
    # Компоненты графа импортов без направления. Изолированные файлы тоже учитываются.
    adjacency = defaultdict(set)
    for a, b in imports:
        adjacency[a].add(b)
        adjacency[b].add(a)
    unseen, largest = set(inventory), 0
    while unseen:
        queue, size = deque([unseen.pop()]), 0
        while queue:
            node = queue.popleft()
            size += 1
            for other in adjacency[node] & unseen:
                unseen.remove(other)
                queue.append(other)
        largest = max(largest, size)
    # Индекс узлов, множества пар и BFS дают O(V+E+F) после чтения входных файлов.
    result.update(source_files=len(files), functions_per_file=callable_count / len(files),
                  classes_per_file=class_count / len(files), imports_per_file=len(imports) / len(files),
                  calls_per_function=len(calls) / callable_count,
                  largest_import_component_share=largest / len(files),
                  usable_for_ml=True, exclusion_reason="")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--source-root", type=Path, help="тот же snapshot, на котором построен граф")
    parser.add_argument("--parser-log", type=Path, help="сохранённый stderr именно этого запуска Graphify")
    parser.add_argument("--warning-review", type=Path, help="проверка синтаксиса/предупреждений с хешами этих входов")
    parser.add_argument("--output", type=Path, help="JSON с шестью признаками и диагностикой")
    args = parser.parse_args()
    result = extract_graph_features(args.graph, args.source_root, args.parser_log, args.warning_review)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
