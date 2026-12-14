"""Символьный граф из файлов и сущностей, подтверждённых синтаксическим разбором."""
from collections import Counter

import torch
from torch_geometric.data import Data

from graph_features import validate_graph
from graphify_to_pyg import LANGUAGES, _CALLSITE


def symbol_graph(raw, paths, files):
    """Возвращает граф PyG и счётчики файлов, символов и связей по типам."""
    nodes, edges = validate_graph(raw)
    positions = {path: i for i, path in enumerate(paths)}
    if not positions or len(positions) != files.num_nodes or len(positions) != len(paths):
        raise ValueError("Инвентарь файлов должен быть непустым, без повторов и совпадать с узлами графа")
    symbols = {key: n for key, n in sorted(nodes.items()) if n.get("_origin") == "ast"
               and n.get("file_type") == "code" and n.get("source_file") in positions
               and (n.get("_callable_class") is True or n.get("_callable") is True)}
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
        if u.get("_origin") != "ast" or v.get("_origin") != "ast" or u.get("file_type") != "code" or v.get("file_type") != "code":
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
        if (relation == "calls" and e.get("source_file") == start
                and _CALLSITE.fullmatch(str(e.get("source_location", "")))):
            pairs["calls"].add((src, dst))
            if start == end:
                within_file.add((src, dst))
    evidence = Counter({relation: len(links) for relation, links in pairs.items()})
    evidence.update(files=k, functions=int(x[:, -2].sum()), classes=int(x[:, -1].sum()),
                    within_file_calls=len(within_file))
    evidence["between_file_calls"] = evidence["calls"] - evidence["within_file_calls"]
    # Связи принадлежности двунаправленны. Импорты и вызовы сохраняют направление.
    all_edges = set().union(*pairs.values())
    all_edges.update((j, i) for relation in ("file_ownership", "class_ownership") for i, j in pairs[relation])
    edge_index = (torch.tensor(sorted(all_edges), dtype=torch.long).T.contiguous()
                  if all_edges else torch.empty((2, 0), dtype=torch.long))
    if evidence["functions"] != int(files.x[:, -2].sum()) or evidence["classes"] != int(files.x[:, -1].sum()):
        raise ValueError("Число символов расходится со счётчиками проверенных файлов")
    return Data(x=x, edge_index=edge_index, num_nodes=len(x)), evidence
