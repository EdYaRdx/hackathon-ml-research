"""Проверки A3 на вымышленных деревьях исходников и экспортах."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

try:
    from graph_a3 import analyze, eligible_at, source_digest, verify_object, withheld_export
except ModuleNotFoundError as e:
    if e.name != "tree_sitter":
        raise
    raise unittest.SkipTest("Для A3 нужна закреплённая среда Graphify") from e


def node(path, name="file", *, function=False, line=1):
    return {
        "id": f"{path}:{name}",
        "label": name,
        "_origin": "ast",
        "file_type": "code",
        "source_file": path,
        "source_location": f"L{line}",
        "_callable": function,
    }


def graph(nodes, edges=()):
    return {
        "graph": {"graphify_version": "0.9.129", "schema_version": 1},
        "directed": True,
        "nodes": list(nodes),
        "links": list(edges),
    }


def edge(a, b, relation="imports_from", line=1):
    return {
        "source": a["id"],
        "target": b["id"],
        "_origin": "ast",
        "relation": relation,
        "source_file": a["source_file"],
        "source_location": f"L{line}",
        "confidence": "EXTRACTED",
        "confidence_score": 1,
    }


class GraphA3Test(unittest.TestCase):
    def test_graph_hash_mismatch_never_produces_a_partial_graph(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            recipe, object_id = "a" * 20, "1-" + "b" * 40
            directory = cache / "objects" / recipe / object_id
            (directory / "source").mkdir(parents=True)
            payload = b"def f():\n    pass\n"
            (directory / "source/a.py").write_bytes(payload)
            blob = json.dumps(graph([node("a.py", "f", function=True)])).encode()
            (directory / "graph.json").write_bytes(blob)
            (directory / "parser.log").write_bytes(b"")
            row = {
                "recipe": recipe,
                "object": object_id,
                "repo_id": 1,
                "sha": "b" * 40,
                "source_tree_sha256": source_digest({"a.py": payload}),
                "graph_sha256": "0" * 64,
                "parser_log_sha256": hashlib.sha256(b"").hexdigest(),
                "staged_source_files": 1,
                "status": "excluded",
            }
            (directory / "result.json").write_text(json.dumps(row), encoding="utf-8")
            result = verify_object(row, cache, {})
            self.assertEqual(result["category"], "file_profile")
            self.assertFalse(result["graph_verified"])
            self.assertIsNone(result["projection"])

    def test_correct_symbol_free_nonempty_and_empty(self):
        result = analyze({"a.py": b"X = 1\n", "empty.py": b""}, graph([node("a.py")]))
        self.assertEqual(result["file_states"], {"verified_no_symbols": 2})
        self.assertEqual(result["projection"]["graph_features"]["graph_imports_per_file"], 0)
        self.assertEqual(result["projection"]["graph_features"]["graph_component_share"], 0.5)
        self.assertEqual(result["projection"]["edges"], [])

    def test_syntax_error_only_in_one_file(self):
        src = {"ok.py": b"def f():\n    pass\n", "bad.py": b"def broken(:\n    pass\n"}
        result = analyze(src, graph([node("ok.py", "f", function=True), node("bad.py")]))
        self.assertEqual(result["syntax_error_files"], 1)
        self.assertEqual(result["graph_verified_files"], 1)
        self.assertAlmostEqual(result["byte_coverage"], len(src["ok.py"]) / sum(map(len, src.values())))
        self.assertFalse(eligible_at(result, 80))

    def test_missing_inventory_and_invalid_index(self):
        src = {"ok.py": b"x = 1\n"}
        with self.assertRaisesRegex(ValueError, "graph_inventory_mismatch"):
            analyze(src, graph([node("removed.py")]))
        a, b = node("ok.py"), node("removed.py")
        with self.assertRaises(ValueError):
            analyze(src, graph([a], [edge(a, b)]))

    def test_absence_of_call_evidence_is_unknown(self):
        src = {"a.py": b"def f():\n    print(1)\n"}
        result = analyze(src, graph([node("a.py", "f", function=True)]))
        self.assertEqual(result["projection"]["graph_features"]["graph_functions_per_file"], 1)
        self.assertIsNone(result["projection"]["graph_features"]["graph_calls_per_function"])
        source_only = analyze(src, None)
        self.assertTrue(source_only["syntax_features"]["syntax_calls_per_file"])
        self.assertIsNone(source_only["projection"])
        self.assertIsNone(source_only["graph_symbol_free_files"])

    def test_unsupported_grammar(self):
        result = analyze({"a.go": b"package a\n"}, graph([node("a.go")]))
        self.assertEqual(result["category"], "file_profile")
        self.assertEqual(result["file_states"], {"unsupported_language": 1})

    def test_local_imports_must_match_source_and_line(self):
        src = {"a.py": b"from .b import f\n", "b.py": b"def f():\n    pass\n", "isolated.py": b"x = 1\n"}
        a, b, c = node("a.py"), node("b.py", "f", function=True), node("isolated.py")
        good = analyze(src, graph([a, b, c], [edge(a, b)]))
        self.assertEqual(good["projection"]["edges"], [(0, 1)])
        self.assertEqual(good["projection"]["graph_features"]["graph_component_share"], 2 / 3)
        bad = analyze(src, graph([a, b, c], [edge(a, c)]))
        self.assertEqual(bad["file_states"]["partial_imports"], 1)

    def test_withheld_export_keeps_original_denominator(self):
        src = {f"{i}.py": b"def f():\n    pass\n" for i in range(10)}
        assembled = graph([node(p, "f", function=True) for p in src])
        result = analyze(src, withheld_export(assembled, {"0.py"}))
        self.assertEqual((result["source_files"], result["graph_verified_files"]), (10, 9))
        self.assertTrue(eligible_at(result, 90))
        self.assertFalse(eligible_at(result, 95))


if __name__ == "__main__":
    unittest.main()
