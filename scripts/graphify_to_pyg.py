"""Преобразование Graphify в файловые графы и стандартизация числовых признаков узлов."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import torch
from torch_geometric.data import Data

from graph_features import EXCLUDED, SUFFIXES, extract_graph_features, validate_graph

LANGUAGE = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".ts": "typescript", ".tsx": "typescript",
    ".go": "go", ".java": "java", ".rs": "rust", ".c": "c", ".cpp": "cpp", ".h": "c-family-header",
    ".cs": "csharp", ".rb": "ruby", ".php": "php", ".kt": "kotlin", ".swift": "swift", ".vue": "vue",
}
LANGUAGES = tuple(sorted(set(LANGUAGE.values())))
NUMERIC_FILE_FEATURES = ("bytes", "lines", "functions", "classes")
_LANGUAGE_INDEX = {language: i for i, language in enumerate(LANGUAGES)}
_CALLSITE = re.compile(r"L[1-9]\d*(?:-L[1-9]\d*)?\Z")


def _file_features(nodes: dict, files: tuple[str, ...], payloads: Mapping[str, bytes]) -> torch.Tensor:
    if set(payloads) != set(files):
        raise ValueError("Для вычисления признаков содержимое должно быть задано для каждого файла из инвентаря")
    positions = {path: i for i, path in enumerate(files)}
    x = torch.zeros((len(files), len(LANGUAGES) + len(NUMERIC_FILE_FEATURES)), dtype=torch.float32)
    for i, path in enumerate(files):
        payload = payloads[path]
        x[i, _LANGUAGE_INDEX[LANGUAGE[Path(path).suffix.lower()]]] = 1
        x[i, -4] = len(payload)
        x[i, -3] = payload.count(b"\n") + bool(payload and not payload.endswith(b"\n"))
    for node in nodes.values():
        i = positions.get(node.get("source_file"))
        if i is not None and node.get("_origin") == "ast" and node.get("file_type") == "code":
            if node.get("_callable_class") is True:
                x[i, -1] += 1
            elif node.get("_callable") is True:
                x[i, -2] += 1
    return x


@dataclass(frozen=True)
class FileFeatureScaler:
    """Оценивает среднее и масштаб числовых признаков после log1p по обучающим файлам."""

    mean: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def fit(cls, train_graphs: Iterable[Data]) -> FileFeatureScaler:
        rows = [g.x[:, len(LANGUAGES):] for g in train_graphs]
        if not rows or any(x.ndim != 2 or x.size(1) != len(NUMERIC_FILE_FEATURES) or not x.size(0) for x in rows):
            raise ValueError("Обучающие графы должны содержать признаки файлов")
        logged = torch.cat(rows).log1p()
        if not torch.isfinite(logged).all():
            raise ValueError("В обучающих признаках файлов есть неконечные значения")
        std, mean = torch.std_mean(logged, dim=0, correction=0)
        return cls(mean, torch.where(std > 0, std, 1))

    def transform(self, graph: Data) -> Data:
        x = graph.x
        if x.ndim != 2 or x.size(1) != len(LANGUAGES) + len(NUMERIC_FILE_FEATURES):
            raise ValueError("В матрице должны быть языковые индикаторы и числовые признаки в заданном порядке")
        view = copy(graph)
        view.x = torch.cat((x[:, :len(LANGUAGES)], (x[:, len(LANGUAGES):].log1p() - self.mean) / self.scale), dim=-1)
        if not torch.isfinite(view.x).all():
            raise ValueError("После стандартизации в признаках файлов появились неконечные значения")
        return view


def build_file_graph(graph: dict, inventory: Iterable[str], *, include_calls: bool = False,
                     payloads: Mapping[str, bytes] | None = None) -> tuple[Data, tuple[str, ...]]:
    """Строит граф файлов. Дуга вызова требует места вызова, найденного статическим разбором."""
    nodes, edges = validate_graph(graph)
    files = tuple(sorted(inventory))
    positions = {path: i for i, path in enumerate(files)}
    if not files or len(positions) != len(files):
        raise ValueError("Инвентарь файлов должен быть непустым и содержать уникальные пути")
    local = {node_id: positions[node["source_file"]] for node_id, node in nodes.items()
             if node.get("_origin") == "ast" and node.get("file_type") == "code"
             and node.get("source_file") in positions}
    pairs = set()
    for edge in edges:
        if edge.get("_origin") != "ast":
            continue
        source_id, target_id = edge["source"], edge["target"]
        start, end = local.get(source_id), local.get(target_id)
        imports = edge["relation"] in {"imports", "imports_from"}
        call = (include_calls and edge["relation"] == "calls"
                and edge.get("confidence") == "EXTRACTED" and edge.get("confidence_score") == 1
                and edge.get("source_file") == nodes[source_id].get("source_file")
                and _CALLSITE.fullmatch(str(edge.get("source_location", ""))) is not None
                and nodes[target_id].get("_callable") is True)
        if (imports or call) and start is not None and end is not None and start != end:
            pairs.add((start, end))
    # PyG ожидает две строки: индексы источников и индексы целей, даже при отсутствии рёбер.
    edge_index = (torch.tensor(tuple(zip(*sorted(pairs))), dtype=torch.long) if pairs
                  else torch.empty((2, 0), dtype=torch.long))
    x = (torch.ones((len(files), 1), dtype=torch.float32) if payloads is None
         else _file_features(nodes, files, payloads))
    return Data(x=x, edge_index=edge_index, num_nodes=len(files)), files


def load_file_graph(object_dir: Path, *, include_calls: bool = False, file_features: bool = False,
                    requalification: tuple[dict, Path] | None = None) -> tuple[Data, tuple[str, ...]]:
    """Загружает проверенный граф из кэша и при необходимости сверяет сертификат A2."""
    record = json.loads((object_dir / "result.json").read_bytes())
    source = object_dir / "source"
    graph = object_dir / "graph.json"
    review = object_dir / "warning_review.json"
    hashes = ("graph_sha256", "source_tree_sha256", "parser_log_sha256")
    if requalification is not None:
        row, review = requalification
        if (row.get("status") != "qualified" or row.get("object") != object_dir.name
                or any(row.get(key) != record.get(key) for key in (*hashes, "recipe", "sha", "repo_id"))
                or sha256(review.read_bytes()).hexdigest() != row.get("a2_review_sha256")):
            raise ValueError("Сертификат A2 не соответствует объекту кэша")
        record = row
    if record.get("usable_for_ml") is not True or record.get("cst_error_files") != 0:
        raise ValueError("Граф из кэша не прошёл техническую проверку")
    current = extract_graph_features(graph, source, object_dir / "parser.log", review if review.is_file() else None)
    if not current["usable_for_ml"] or any(current.get(key) != record.get(key) for key in hashes):
        raise ValueError("Граф из кэша расходится с проверенными входными данными")
    inventory = {p.relative_to(source).as_posix(): p for p in source.rglob("*") if p.is_file() and not p.is_symlink()
                 and p.suffix.lower() in SUFFIXES and not p.name.endswith((".min.js", ".d.ts"))
                 and not EXCLUDED.intersection(p.relative_to(source).parts)}
    payloads = {name: p.read_bytes() for name, p in inventory.items()} if file_features else None
    return build_file_graph(json.loads(graph.read_bytes()), inventory, include_calls=include_calls, payloads=payloads)
