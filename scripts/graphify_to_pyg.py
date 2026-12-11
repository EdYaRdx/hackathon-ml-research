"""One PyG node per staged file, with directed local AST imports only."""
from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path

import torch
from torch_geometric.data import Data

from graph_features import EXCLUDED, SUFFIXES, extract_graph_features, validate_graph


def build_file_graph(graph: dict, inventory: Iterable[str]) -> tuple[Data, tuple[str, ...]]:
    """Project a validated Graphify graph onto a deterministic file index."""
    nodes, edges = validate_graph(graph)
    files = tuple(sorted(inventory))
    positions = {path: i for i, path in enumerate(files)}
    if not files or len(positions) != len(files):
        raise ValueError("File inventory must be nonempty and unique")
    local = {node_id: positions[node["source_file"]] for node_id, node in nodes.items()
             if node.get("_origin") == "ast" and node.get("file_type") == "code"
             and node.get("source_file") in positions}
    pairs = set()
    for edge in edges:
        if edge.get("_origin") != "ast" or edge["relation"] not in {"imports", "imports_from"}:
            continue
        start, end = local.get(edge["source"]), local.get(edge["target"])
        if start is not None and end is not None and start != end:
            pairs.add((start, end))
    edge_index = (torch.tensor(tuple(zip(*sorted(pairs))), dtype=torch.long) if pairs
                  else torch.empty((2, 0), dtype=torch.long))
    return Data(x=torch.ones((len(files), 1), dtype=torch.float32), edge_index=edge_index, num_nodes=len(files)), files


def load_file_graph(object_dir: Path) -> tuple[Data, tuple[str, ...]]:
    """Load a technically qualified cache object; the caller must select eligible manifest rows."""
    record = json.loads((object_dir / "result.json").read_bytes())
    if record.get("usable_for_ml") is not True or record.get("cst_error_files") != 0:
        raise ValueError("Cache object was not technically qualified")
    source = object_dir / "source"
    graph = object_dir / "graph.json"
    review = object_dir / "warning_review.json"
    current = extract_graph_features(graph, source, object_dir / "parser.log", review if review.is_file() else None)
    if (not current["usable_for_ml"] or any(current.get(key) != record.get(key) for key in
            ("graph_sha256", "source_tree_sha256", "parser_log_sha256"))):
        raise ValueError("Cache object disagrees with its qualified inputs")
    inventory = (p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file() and not p.is_symlink()
                 and p.suffix.lower() in SUFFIXES and not p.name.endswith((".min.js", ".d.ts"))
                 and not EXCLUDED.intersection(p.relative_to(source).parts))
    return build_file_graph(json.loads(graph.read_bytes()), inventory)
