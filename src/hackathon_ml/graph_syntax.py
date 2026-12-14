"""Независимые синтаксические измерения A3 на сохранённых байтах."""

import ast
import posixpath
import warnings
from collections import Counter
from dataclasses import dataclass
from importlib import import_module
from pathlib import PurePosixPath

from tree_sitter import Language, Parser

CST_PARSERS = {
    ".py": ("python", "language"),
    ".js": ("javascript", "language"),
    ".jsx": ("javascript", "language"),
    ".ts": ("typescript", "language_typescript"),
    ".tsx": ("typescript", "language_tsx"),
}

JS_FUNCTIONS = {
    "function_declaration",
    "generator_function_declaration",
    "method_definition",
    "method_signature",
    "abstract_method_signature",
}
JS_EXPRESSIONS = {"function_expression", "generator_function", "arrow_function"}
JS_CLASSES = {"class_declaration", "abstract_class_declaration", "class"}
WEB_SUFFIXES = (".js", ".jsx", ".ts", ".tsx")


@dataclass(frozen=True)
class Syntax:
    """Счётчики относятся только к поддержанным формам синтаксиса."""

    state: str
    declarations: Counter[tuple[str, int, str]]
    imports: int = 0
    local_imports: tuple[tuple[int, int, str], ...] = ()
    unresolved_relative: int = 0
    calls: frozenset[tuple[int, str]] = frozenset()
    call_count: int = 0
    anonymous: int = 0


def local_import(rel: str, value: str, inventory: set[str]) -> str | None:
    """Разрешает однозначный относительный путь в пределах инвентаря."""
    stem = posixpath.normpath(posixpath.join(posixpath.dirname(rel), value))
    paths = (
        {stem}
        if PurePosixPath(stem).suffix
        else {*(stem + ext for ext in WEB_SUFFIXES), *(stem + "/index" + ext for ext in WEB_SUFFIXES)}
    )
    matches = paths & inventory
    return next(iter(matches)) if len(matches) == 1 else None


def python_import(rel, node, inventory):
    parent = PurePosixPath(rel).parent
    for _ in range(node.level - 1):
        parent /= ".."
    names = [node.module] if node.module else [alias.name for alias in node.names]
    for name in names:
        stem = posixpath.normpath(str(parent.joinpath(*name.split("."))))
        matches = {stem + ".py", stem + "/__init__.py"} & inventory
        yield next(iter(matches)) if len(matches) == 1 else None


def python_syntax(rel: str, payload: bytes, inventory: set[str]) -> Syntax:
    """Считает объявления и вызовы Python AST; относительные импорты сверяет с инвентарём."""
    decl, targets, calls = Counter(), [], set()
    imports = missing = call_count = anonymous = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for node in ast.walk(ast.parse(payload)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                decl[kind, node.lineno, node.name] += 1
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.ImportFrom) and node.module == "__future__" and not node.level:
                    continue
                imports += len(node.names)
                if isinstance(node, ast.ImportFrom) and node.level:
                    for target in python_import(rel, node, inventory):
                        if target is None:
                            missing += 1
                        else:
                            targets.append((node.lineno, node.end_lineno, target))
            if isinstance(node, ast.Lambda):
                anonymous += 1
            if isinstance(node, ast.Call):
                call_count += 1
                name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else None
                )
                if name:
                    calls.add((node.lineno, name))
    return Syntax(
        "syntax_ok", decl, imports, tuple(targets), missing, frozenset(calls), call_count, anonymous
    )


def text(node):
    return node.text.decode("utf-8") if node is not None else ""


def javascript_syntax(rel, root, inventory):
    decl, targets, calls = Counter(), [], set()
    imports = missing = call_count = anonymous = 0
    stack = [root]
    while stack:
        node = stack.pop()
        stack.extend(node.named_children)
        line = node.start_point.row + 1
        if node.type in JS_FUNCTIONS | JS_CLASSES | JS_EXPRESSIONS:
            name = text(node.child_by_field_name("name"))
            if not name and node.type in JS_EXPRESSIONS and node.parent.type == "variable_declarator":
                identifier = node.parent.child_by_field_name("name")
                if identifier is not None and identifier.type == "identifier":
                    name = text(identifier)
            if name:
                decl["class" if node.type in JS_CLASSES else "function", line, name] += 1
            else:
                anonymous += 1
        if node.type in {"import_statement", "export_statement"}:
            value = text(node.child_by_field_name("source"))[1:-1]
            if value:
                imports += 1
                if value.startswith(("./", "../")) or value in {".", ".."}:
                    target = local_import(rel, value, inventory)
                    if target is None:
                        missing += 1
                    else:
                        targets.append((line, node.end_point.row + 1, target))
        if node.type in {"call_expression", "new_expression"}:
            call_count += 1
            expr = node.child_by_field_name("function") or node.child_by_field_name("constructor")
            if expr is not None and expr.type == "member_expression":
                expr = expr.child_by_field_name("property")
            if expr is not None and expr.type in {"identifier", "property_identifier"}:
                calls.add((line, text(expr)))
    return Syntax(
        "syntax_ok", decl, imports, tuple(targets), missing, frozenset(calls), call_count, anonymous
    )


def measure_syntax(rel: str, payload: bytes, inventory: set[str], parsers: dict) -> Syntax:
    suffix = PurePosixPath(rel).suffix.lower()
    if suffix not in CST_PARSERS:
        return Syntax("unsupported_language", Counter())
    module, entry = CST_PARSERS[suffix]
    if (module, entry) not in parsers:
        grammar = import_module(f"tree_sitter_{module}")
        parsers[module, entry] = Parser(Language(getattr(grammar, entry)()))
    root = parsers[module, entry].parse(payload).root_node
    if root.has_error:
        return Syntax("syntax_error", Counter())
    try:
        if suffix == ".py":
            return python_syntax(rel, payload, inventory)
        return javascript_syntax(rel, root, inventory)
    except SyntaxError:
        return Syntax("syntax_error", Counter())
    except (UnicodeError, RecursionError, ValueError):
        return Syntax("unknown", Counter())
