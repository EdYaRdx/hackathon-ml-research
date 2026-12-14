"""Преобразование Graphify в файловые графы и стандартизация числовых признаков узлов."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .graph_features import EXCLUDED, SUFFIXES, extract_graph_features, validate_graph

LANGUAGE = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".java": "java",
    ".rs": "rust",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c-family-header",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".kt": "kotlin",
    ".swift": "swift",
    ".vue": "vue",
}
LANGUAGES = tuple(sorted(set(LANGUAGE.values())))
NUMERIC_FILE_FEATURES = ("bytes", "lines", "functions", "classes")
_LANGUAGE_INDEX = {language: i for i, language in enumerate(LANGUAGES)}
_CALLSITE = re.compile(r"L[1-9]\d*(?:-L[1-9]\d*)?\Z")


def _file_features(nodes: dict, files: tuple[str, ...], payloads: Mapping[str, bytes]) -> torch.Tensor:
    if set(payloads) != set(files):
        raise ValueError(
            "Для вычисления признаков содержимое должно быть задано для каждого файла из инвентаря"
        )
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
        rows = [g.x[:, len(LANGUAGES) :] for g in train_graphs]
        if not rows or any(
            x.ndim != 2 or x.size(1) != len(NUMERIC_FILE_FEATURES) or not x.size(0) for x in rows
        ):
            raise ValueError("Обучающие графы должны содержать признаки файлов")
        logged = torch.cat(rows).log1p()
        if not torch.isfinite(logged).all():
            raise ValueError("В обучающих признаках файлов есть неконечные значения")
        std, mean = torch.std_mean(logged, dim=0, correction=0)
        return cls(mean, torch.where(std > 0, std, 1))

    def transform(self, graph: Data) -> Data:
        x = graph.x
        if x.ndim != 2 or x.size(1) != len(LANGUAGES) + len(NUMERIC_FILE_FEATURES):
            raise ValueError(
                "В матрице должны быть языковые индикаторы и числовые признаки в заданном порядке"
            )
        view = copy(graph)
        view.x = torch.cat(
            (x[:, : len(LANGUAGES)], (x[:, len(LANGUAGES) :].log1p() - self.mean) / self.scale), dim=-1
        )
        if not torch.isfinite(view.x).all():
            raise ValueError("После стандартизации в признаках файлов появились неконечные значения")
        return view


def build_file_graph(
    graph: dict,
    inventory: Iterable[str],
    *,
    include_calls: bool = False,
    payloads: Mapping[str, bytes] | None = None,
) -> tuple[Data, tuple[str, ...]]:
    """Строит граф файлов. Дуга вызова требует места вызова, найденного статическим разбором."""
    nodes, edges = validate_graph(graph)
    files = tuple(sorted(inventory))
    positions = {path: i for i, path in enumerate(files)}
    if not files or len(positions) != len(files):
        raise ValueError("Инвентарь файлов должен быть непустым и содержать уникальные пути")
    local = {
        node_id: positions[node["source_file"]]
        for node_id, node in nodes.items()
        if node.get("_origin") == "ast"
        and node.get("file_type") == "code"
        and node.get("source_file") in positions
    }
    pairs = set()
    for edge in edges:
        if edge.get("_origin") != "ast":
            continue
        source_id, target_id = edge["source"], edge["target"]
        start, end = local.get(source_id), local.get(target_id)
        imports = edge["relation"] in {"imports", "imports_from"}
        call = (
            include_calls
            and edge["relation"] == "calls"
            and edge.get("confidence") == "EXTRACTED"
            and edge.get("confidence_score") == 1
            and edge.get("source_file") == nodes[source_id].get("source_file")
            and _CALLSITE.fullmatch(str(edge.get("source_location", ""))) is not None
            and nodes[target_id].get("_callable") is True
        )
        if (imports or call) and start is not None and end is not None and start != end:
            pairs.add((start, end))
    # PyG ожидает две строки: индексы источников и индексы целей, даже при отсутствии рёбер.
    edge_index = (
        torch.tensor(tuple(zip(*sorted(pairs), strict=True)), dtype=torch.long)
        if pairs
        else torch.empty((2, 0), dtype=torch.long)
    )
    x = (
        torch.ones((len(files), 1), dtype=torch.float32)
        if payloads is None
        else _file_features(nodes, files, payloads)
    )
    return Data(x=x, edge_index=edge_index, num_nodes=len(files)), files


def load_file_graph(
    object_dir: Path,
    *,
    include_calls: bool = False,
    file_features: bool = False,
    requalification: tuple[dict, Path] | None = None,
) -> tuple[Data, tuple[str, ...]]:
    """Загружает проверенный граф из кэша и при необходимости сверяет сертификат A2."""
    record = json.loads((object_dir / "result.json").read_bytes())
    source = object_dir / "source"
    graph = object_dir / "graph.json"
    review = object_dir / "warning_review.json"
    hashes = ("graph_sha256", "source_tree_sha256", "parser_log_sha256")
    if requalification is not None:
        row, review = requalification
        if (
            row.get("status") != "qualified"
            or row.get("object") != object_dir.name
            or any(row.get(key) != record.get(key) for key in (*hashes, "recipe", "sha", "repo_id"))
            or sha256(review.read_bytes()).hexdigest() != row.get("a2_review_sha256")
        ):
            raise ValueError("Сертификат A2 не соответствует объекту кэша")
        record = row
    if record.get("usable_for_ml") is not True or record.get("cst_error_files") != 0:
        raise ValueError("Граф из кэша не прошёл техническую проверку")
    current = extract_graph_features(
        graph, source, object_dir / "parser.log", review if review.is_file() else None
    )
    if not current["usable_for_ml"] or any(current.get(key) != record.get(key) for key in hashes):
        raise ValueError("Граф из кэша расходится с проверенными входными данными")
    inventory = {
        p.relative_to(source).as_posix(): p
        for p in source.rglob("*")
        if p.is_file()
        and not p.is_symlink()
        and p.suffix.lower() in SUFFIXES
        and not p.name.endswith((".min.js", ".d.ts"))
        and not EXCLUDED.intersection(p.relative_to(source).parts)
    }
    payloads = {name: p.read_bytes() for name, p in inventory.items()} if file_features else None
    return build_file_graph(
        json.loads(graph.read_bytes()), inventory, include_calls=include_calls, payloads=payloads
    )


def symbol_graph(raw: dict, paths: tuple[str, ...], files: Data) -> tuple[Data, Counter]:
    """Возвращает граф PyG и счётчики файлов, символов и связей по типам."""
    nodes, edges = validate_graph(raw)
    positions = {path: i for i, path in enumerate(paths)}
    if not positions or len(positions) != files.num_nodes or len(positions) != len(paths):
        raise ValueError("Инвентарь файлов должен быть непустым, без повторов и совпадать с узлами графа")
    symbols = {
        key: n
        for key, n in sorted(nodes.items())
        if n.get("_origin") == "ast"
        and n.get("file_type") == "code"
        and n.get("source_file") in positions
        and (n.get("_callable_class") is True or n.get("_callable") is True)
    }
    k = len(paths)
    indices = {key: i for i, key in enumerate(symbols, k)}
    language = len(LANGUAGES)
    x = torch.zeros((k + len(symbols), language + 3), dtype=torch.float32)
    x[:k, :language] = files.x[:, :language]
    x[:k, language] = 1
    pairs: dict[str, set] = {rel: set() for rel in ("file_ownership", "class_ownership", "imports", "calls")}
    for key, node in symbols.items():
        file, i = positions[node["source_file"]], indices[key]
        x[i, :language] = x[file, :language]
        x[i, language + (2 if node.get("_callable_class") else 1)] = 1
        pairs["file_ownership"].add((file, i))
    within_file = set()
    for e in edges:
        a, b = e["source"], e["target"]
        u, v = nodes[a], nodes[b]
        if e.get("_origin") != "ast" or e.get("confidence") != "EXTRACTED" or e.get("confidence_score") != 1:
            continue
        if (
            u.get("_origin") != "ast"
            or v.get("_origin") != "ast"
            or u.get("file_type") != "code"
            or v.get("file_type") != "code"
        ):
            continue
        start, end = u.get("source_file"), v.get("source_file")
        if start not in positions or end not in positions:
            continue
        relation = e["relation"]
        if relation in {"imports", "imports_from"} and start != end:
            pairs["imports"].add((positions[start], positions[end]))
        if a == b or a not in symbols or b not in symbols:
            continue
        src, dst = indices[a], indices[b]
        if relation in {"contains", "method"} and start == end and u.get("_callable_class") is True:
            pairs["class_ownership"].add((src, dst))
        if (
            relation == "calls"
            and e.get("source_file") == start
            and _CALLSITE.fullmatch(str(e.get("source_location", "")))
        ):
            pairs["calls"].add((src, dst))
            if start == end:
                within_file.add((src, dst))
    evidence = Counter({relation: len(links) for relation, links in pairs.items()})
    evidence.update(
        files=k,
        functions=int(x[:, -2].sum()),
        classes=int(x[:, -1].sum()),
        within_file_calls=len(within_file),
    )
    evidence["between_file_calls"] = evidence["calls"] - evidence["within_file_calls"]
    # Связи принадлежности двунаправленны. Импорты и вызовы сохраняют направление.
    all_edges = set().union(*pairs.values())
    all_edges.update((j, i) for relation in ("file_ownership", "class_ownership") for i, j in pairs[relation])
    edge_index = (
        torch.tensor(sorted(all_edges), dtype=torch.long).T.contiguous()
        if all_edges
        else torch.empty((2, 0), dtype=torch.long)
    )
    if evidence["functions"] != int(files.x[:, -2].sum()) or evidence["classes"] != int(files.x[:, -1].sum()):
        raise ValueError("Число символов расходится со счётчиками проверенных файлов")
    return Data(x=x, edge_index=edge_index, num_nodes=len(x)), evidence


@dataclass(frozen=True)
class Inputs:
    """Связанные таблица, графы, разбиения и отпечатки одного исследовательского входа."""

    folds: list[dict]
    frame: pd.DataFrame
    graphs: dict[str, Data]
    calls: dict[str, torch.Tensor]
    fingerprint: dict
    file_paths: dict[str, tuple[str, ...]]


def code_profile(graph: Data) -> np.ndarray:
    """Возвращает суммы счётчиков и доли языков внутри одного проекта."""
    x = graph.x.numpy().astype(np.float64, copy=False)
    n = len(LANGUAGES)
    return np.r_[np.log1p(x.shape[0]), np.log1p(x[:, n:].sum(axis=0)), x[:, :n].mean(axis=0)]


def graph_sets(
    inputs: Inputs, train: pd.DataFrame, test: pd.DataFrame, blocks: dict
) -> tuple[list[Data], list[Data]]:
    """Масштабирует файловые признаки по train и связывает граф с его меткой и строкой."""
    scaler = FileFeatureScaler.fit(inputs.graphs[pid] for pid in train.index)

    def samples(frame, tabular):
        graphs = []
        for pid, label, tab in zip(frame.index, frame.is_winner, tabular, strict=True):
            g = scaler.transform(inputs.graphs[pid])
            graphs.append(
                Data(
                    x=g.x,
                    edge_index=g.edge_index,
                    num_nodes=g.num_nodes,
                    y=torch.tensor([label], dtype=torch.float32),
                    tabular=torch.tensor(tab[None, :], dtype=torch.float32),
                )
            )
        return graphs

    return (samples(train, blocks["lr_original"][0]), samples(test, blocks["lr_original"][1]))


def graphs_from_projection(frame: pd.DataFrame, rows: dict[str, dict]) -> Inputs:
    """Преобразует проверенные файловые проекции A3, сохраняя порядок строк frame."""
    graphs = {}
    for pid in frame.index:
        row = rows[pid]
        projected = row["projection"]
        nodes = projected["nodes"]
        if not nodes or any(
            len(pair) != 2 or not (0 <= pair[0] < len(nodes) and 0 <= pair[1] < len(nodes))
            for pair in projected["edges"]
        ):
            raise ValueError("Некорректная файловая проекция A3")
        x = torch.zeros((len(nodes), len(LANGUAGES) + 4), dtype=torch.float32)
        for i, (suffix, *numbers) in enumerate(nodes):
            x[i, LANGUAGES.index(LANGUAGE[suffix])] = 1
            x[i, -4:] = torch.tensor(numbers, dtype=torch.float32)
        edge_index = (
            torch.tensor(projected["edges"], dtype=torch.long).T.contiguous()
            if projected["edges"]
            else torch.empty((2, 0), dtype=torch.long)
        )
        graphs[pid] = Data(x=x, edge_index=edge_index, num_nodes=len(nodes))
    return Inputs([], frame, graphs, {}, {}, {})
