import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(
    importlib.util.find_spec("tree_sitter_python") and importlib.util.find_spec("tree_sitter_javascript"),
    "Нужна закреплённая среда Graphify",
)
class WarningReviewTests(unittest.TestCase):
    def review(self, extension, statement, trailer="", *, changed=False, import_line=None):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
            from graph_features import extract_graph_features
            from graph_warning_recheck import review_object

            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                source = root / "source"
                source.mkdir()
                neutral, code = f"config{extension}", "main.py"
                (source / neutral).write_text(statement, encoding="utf-8")
                (source / code).write_text("def f(): return 42\n", encoding="utf-8")
                graph = root / "graph.json"
                links = (
                    []
                    if import_line is None
                    else [
                        {
                            "source": "0",
                            "target": "1",
                            "_origin": "ast",
                            "relation": "imports_from",
                            "source_file": neutral,
                            "source_location": f"L{import_line}",
                        }
                    ]
                )
                graph.write_text(
                    json.dumps(
                        {
                            "directed": True,
                            "graph": {"schema_version": 1, "graphify_version": "0.9.129"},
                            "nodes": [
                                {
                                    "id": str(i),
                                    "_origin": "ast",
                                    "file_type": "code",
                                    "source_file": name,
                                    "_callable": name == code,
                                }
                                for i, name in enumerate((neutral, code))
                            ],
                            "links": links,
                        }
                    ),
                    encoding="utf-8",
                )
                log = root / "parser.log"
                log.write_text(
                    f"warning: 1 code file(s) yielded no symbols (0.01 MB) — a data file, or source this extractor models no symbols for: {neutral}{trailer}\n",
                    encoding="utf-8",
                )
                original = extract_graph_features(graph, source, log)
                if changed:
                    (source / neutral).write_text(statement + "\n", encoding="utf-8")
                return review_object(root, original, root / "review.json")

    def test_literal_configuration_qualifies_without_discarding_its_file(self):
        for suffix, payload in (
            (".py", 'VALUES = {"build": [1, 2]}'),
            (".js", "export const VALUES = {build: [1, 2]}"),
        ):
            with self.subTest(suffix=suffix):
                approved, status = self.review(suffix, payload)
                self.assertEqual(status, "qualified")
                self.assertEqual(approved["source_files"], 2)
                self.assertEqual(approved["functions_per_file"], 0.5)

    def test_calls_spreads_syntax_errors_and_late_diagnostics_are_not_neutral(self):
        cases = (
            (".py", "VALUES = build()", "", "executable_or_unproven_module"),
            (".js", "export const DATA = {...dynamic}", "", "executable_or_unproven_module"),
            (".js", "configure()", "", "executable_or_unproven_module"),
            (".py", "VALUES = [", "", "independent_syntax_error"),
            (".js", "const NUM = 7", "\nshutdown warning", "warnings_not_fully_enumerated"),
        )
        for suffix, payload, trailer, expected in cases:
            with self.subTest(payload=payload, trailer=trailer):
                self.assertEqual(self.review(suffix, payload, trailer), (None, expected))
        self.assertEqual(self.review(".py", "CONSTANT = 1", changed=True), (None, "input_hash_mismatch"))

    def test_literal_module_requires_a_relative_import_at_its_declaration(self):
        source = "from .main import f\nDATA = [1]\n"
        self.assertEqual(self.review(".py", source), (None, "import_not_evidenced"))
        self.assertEqual(self.review(".py", source, import_line=2), (None, "import_not_evidenced"))
        self.assertEqual(
            self.review(".py", source.replace(".main", ".missing"), import_line=1),
            (None, "import_not_evidenced"),
        )
        self.assertEqual(
            self.review(".py", "from .main import f; from .main import f\nDATA = [1]\n", import_line=1),
            (None, "import_not_evidenced"),
        )
        approved, status = self.review(".py", source, import_line=1)
        self.assertEqual(status, "qualified")
        self.assertEqual(approved["imports_per_file"], 0.5)
