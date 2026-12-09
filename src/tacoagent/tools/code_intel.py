from __future__ import annotations

import ast
import importlib
import importlib.util
from functools import lru_cache
from pathlib import Path
from typing import Any

_LANGUAGE_BY_SUFFIX = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".cs": "c_sharp",
    ".rb": "ruby",
    ".php": "php",
}

_GRAMMAR_MODULES = {
    "javascript": ("tree_sitter_javascript", "language"),
    "typescript": ("tree_sitter_typescript", "language_typescript"),
    "tsx": ("tree_sitter_typescript", "language_tsx"),
    "java": ("tree_sitter_java", "language"),
    "go": ("tree_sitter_go", "language"),
    "rust": ("tree_sitter_rust", "language"),
    "c": ("tree_sitter_c", "language"),
    "cpp": ("tree_sitter_cpp", "language"),
    "c_sharp": ("tree_sitter_c_sharp", "language"),
    "ruby": ("tree_sitter_ruby", "language"),
    "php": ("tree_sitter_php", "language_php"),
}

# Node type -> normalized symbol kind. Python is handled by the ast adapter.
_SYMBOL_TYPES = {
    "javascript": {
        "class_declaration": "class",
        "function_declaration": "function",
        "generator_function_declaration": "function",
        "method_definition": "method",
    },
    "typescript": {
        "class_declaration": "class",
        "abstract_class_declaration": "class",
        "interface_declaration": "interface",
        "function_declaration": "function",
        "method_definition": "method",
        "method_signature": "method",
        "abstract_method_signature": "method",
        "enum_declaration": "enum",
        "type_alias_declaration": "type",
    },
    "tsx": {
        "class_declaration": "class",
        "abstract_class_declaration": "class",
        "interface_declaration": "interface",
        "function_declaration": "function",
        "method_definition": "method",
        "method_signature": "method",
        "abstract_method_signature": "method",
        "enum_declaration": "enum",
        "type_alias_declaration": "type",
    },
    "java": {
        "class_declaration": "class",
        "interface_declaration": "interface",
        "enum_declaration": "enum",
        "record_declaration": "record",
        "annotation_type_declaration": "annotation",
        "method_declaration": "method",
        "constructor_declaration": "constructor",
    },
    "go": {
        "function_declaration": "function",
        "method_declaration": "method",
        "type_declaration": "type",
    },
    "rust": {
        "function_item": "function",
        "struct_item": "struct",
        "enum_item": "enum",
        "trait_item": "trait",
        "impl_item": "impl",
        "mod_item": "module",
        "type_item": "type",
    },
    "c": {
        "function_definition": "function",
        "struct_specifier": "struct",
        "union_specifier": "union",
        "enum_specifier": "enum",
        "type_definition": "type",
    },
    "cpp": {
        "function_definition": "function",
        "struct_specifier": "struct",
        "union_specifier": "union",
        "enum_specifier": "enum",
        "type_definition": "type",
        "class_specifier": "class",
        "namespace_definition": "namespace",
    },
    "c_sharp": {
        "class_declaration": "class",
        "interface_declaration": "interface",
        "enum_declaration": "enum",
        "namespace_declaration": "namespace",
        "method_declaration": "method",
        "constructor_declaration": "constructor",
        "property_declaration": "property",
    },
    "ruby": {
        "method": "method",
        "singleton_method": "method",
        "class": "class",
        "module": "module",
    },
    "php": {
        "class_declaration": "class",
        "interface_declaration": "interface",
        "trait_declaration": "trait",
        "function_definition": "function",
        "method_declaration": "method",
    },
}

_IMPORT_TYPES = {
    "javascript": {"import_statement"},
    "typescript": {"import_statement"},
    "tsx": {"import_statement"},
    "java": {"import_declaration"},
    "go": {"import_declaration", "package_clause"},
    "rust": {"use_declaration"},
    "c": {"preproc_include"},
    "cpp": {"preproc_include"},
    "c_sharp": {"using_directive"},
    "ruby": set(),
    "php": {"namespace_use_declaration"},
}

_ARROW_VALUE_TYPES = {"arrow_function", "function_expression", "generator_function"}


_IDENT_TYPES = {
    "identifier", "type_identifier", "field_identifier",
    "property_identifier", "name", "constant",
}


class UnsupportedLanguageError(ValueError):
    """Raised when no adapter can outline a file's language."""


SUPPORTED_LANGUAGES = frozenset(_LANGUAGE_BY_SUFFIX.values())


def detect_language(path: Path) -> str | None:
    return _LANGUAGE_BY_SUFFIX.get(path.suffix.lower())


def _first_doc_line(node: ast.AST) -> str:
    doc = ast.get_docstring(node) or ""
    for line in doc.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _python_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        arguments = ast.unparse(node.args)
    except Exception:  # pragma: no cover - defensive for exotic argument nodes
        arguments = "..."
    return f"{node.name}({arguments})"


def _python_class_signature(node: ast.ClassDef) -> str:
    if not node.bases:
        return f"class {node.name}"
    try:
        bases = ast.unparse(node.bases)
    except Exception:  # pragma: no cover - defensive for exotic base expressions
        bases = "..."
    return f"class {node.name}({bases})"


def _python_symbol(node: ast.AST, kind: str, prefix: str = "") -> dict[str, Any]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        signature = _python_signature(node)
        if isinstance(node, ast.AsyncFunctionDef):
            signature = f"async {signature}"
    else:
        signature = _python_class_signature(node)  # type: ignore[arg-type]
    return {
        "name": f"{prefix}{node.name}",  # type: ignore[attr-defined]
        "kind": kind,
        "line": node.lineno,
        "end_line": getattr(node, "end_lineno", node.lineno) or node.lineno,
        "signature": signature,
        "parent": prefix.rstrip(".") or None,
        "visibility": None,
        "doc": _first_doc_line(node),
    }


def _outline_python(source: str, file_path: str) -> dict[str, Any]:
    try:
        tree = ast.parse(source, filename=file_path)
    except SyntaxError as exc:
        return {
            "language": "python",
            "adapter": "ast",
            "confidence": "low",
            "symbols": [],
            "imports": [],
            "parse_errors": [{
                "line": exc.lineno,
                "text": f"SyntaxError: {exc.msg}",
            }],
        }

    symbols: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            symbols.append(_python_symbol(node, kind))
        elif isinstance(node, ast.ClassDef):
            symbols.append(_python_symbol(node, "class"))
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    kind = "async_method" if isinstance(child, ast.AsyncFunctionDef) else "method"
                    symbols.append(_python_symbol(child, kind, prefix=f"{node.name}."))

    imports: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            names = ", ".join(
                alias.asname or alias.name for alias in node.names
            )
            imports.append({"line": node.lineno, "text": f"import {names}"})
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            names = ", ".join(
                alias.asname or alias.name for alias in node.names
            )
            imports.append({"line": node.lineno, "text": f"from {module} import {names}"})

    return {
        "language": "python",
        "adapter": "ast",
        "confidence": "high",
        "symbols": symbols,
        "imports": imports,
        "parse_errors": [],
    }


@lru_cache(maxsize=None)
def _load_parser(language: str):
    if importlib.util.find_spec("tree_sitter") is None:
        raise UnsupportedLanguageError(
            "tree-sitter is not installed. Install it with: pip install 'tacoagent[multilang]'"
        )
    module_name, factory_name = _GRAMMAR_MODULES[language]
    if importlib.util.find_spec(module_name) is None:
        raise UnsupportedLanguageError(
            f"Grammar for {language} is not installed. Install it with: pip install {module_name.replace('_', '-')}"
        )
    tree_sitter = importlib.import_module("tree_sitter")
    grammar = importlib.import_module(module_name)
    language_object = tree_sitter.Language(getattr(grammar, factory_name)())
    try:
        return tree_sitter.Parser(language_object)
    except TypeError:  # older tree-sitter releases require set_language
        parser = tree_sitter.Parser()
        parser.set_language(language_object)
        return parser


def _node_text(node, source: bytes, limit: int = 200) -> str:
    text = source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
    return " ".join(text.split())[:limit]


def _node_name(node, source: bytes) -> str:
    for field in ("name", "type", "declarator"):
        child = node.child_by_field_name(field)
        if child is not None:
            found = _identifier_text(child, source)
            if found:
                return found
    return _first_identifier(node, source)


def _identifier_text(node, source: bytes, depth: int = 0) -> str:
    if depth > 4:
        return ""
    if node.type in _IDENT_TYPES:
        return _node_text(node, source, 120)
    for field in ("name", "declarator", "type"):
        child = node.child_by_field_name(field)
        if child is not None:
            found = _identifier_text(child, source, depth + 1)
            if found:
                return found
    return ""


def _first_identifier(node, source: bytes, depth: int = 0) -> str:
    if depth > 4:
        return ""
    for child in node.named_children:
        if child.type in _IDENT_TYPES:
            return _node_text(child, source, 120)
    for child in node.named_children:
        found = _first_identifier(child, source, depth + 1)
        if found:
            return found
    return ""


def _node_signature(node, source: bytes) -> str:
    body = node.child_by_field_name("body")
    end = body.start_byte if body is not None else node.end_byte
    text = source[node.start_byte:end].decode("utf-8", errors="replace")
    text = " ".join(text.split()).rstrip(":{")
    return text[:160]


def _symbol_kind(node, language: str, parent_kind: str | None = None) -> str | None:
    if node.type == "variable_declarator":
        value = node.child_by_field_name("value")
        if value is not None and value.type in _ARROW_VALUE_TYPES:
            return "function"
        return None
    if language == "rust" and node.type == "function_item" and parent_kind == "impl":
        return "method"
    return _SYMBOL_TYPES.get(language, {}).get(node.type)


def _collect_symbols(
    node,
    source: bytes,
    language: str,
    parent: str = "",
    parent_kind: str | None = None,
) -> list[dict[str, Any]]:
    symbols: list[dict[str, Any]] = []
    # named_children excludes keywords and punctuation, which otherwise match
    # symbol types such as Ruby's `class` keyword token.
    for child in node.named_children:
        kind = _symbol_kind(child, language, parent_kind)
        if kind is None:
            symbols.extend(
                _collect_symbols(child, source, language, parent, parent_kind)
            )
            continue
        name = _node_name(child, source)
        if not name:
            signature = _node_signature(child, source)
            tokens = signature.split("(")[0].split()
            name = tokens[-1] if tokens else ""
        if not name:
            continue
        qualified = f"{parent}.{name}" if parent else name
        symbols.append({
            "name": qualified,
            "kind": kind,
            "line": child.start_point[0] + 1,
            "end_line": child.end_point[0] + 1,
            "signature": _node_signature(child, source),
            "parent": parent or None,
            "visibility": None,
            "doc": "",
        })
        symbols.extend(
            _collect_symbols(child, source, language, qualified, kind)
        )
    return symbols


def _collect_imports(root, source: bytes, language: str) -> list[dict[str, Any]]:
    import_types = _IMPORT_TYPES.get(language, set())
    imports: list[dict[str, Any]] = []
    for child in root.named_children:
        if child.type in import_types:
            imports.append({
                "line": child.start_point[0] + 1,
                "text": _node_text(child, source),
            })
    return imports


def _collect_errors(node, source: bytes, errors: list[dict[str, Any]], limit: int = 20) -> None:
    if len(errors) >= limit:
        return
    if node.type == "ERROR" or node.is_missing:
        errors.append({
            "line": node.start_point[0] + 1,
            "text": _node_text(node, source, 120),
        })
    for child in node.children:
        if len(errors) >= limit:
            return
        _collect_errors(child, source, errors, limit)


def _outline_tree_sitter(source: str, language: str) -> dict[str, Any]:
    parser = _load_parser(language)
    source_bytes = source.encode("utf-8")
    tree = parser.parse(source_bytes)
    symbols = _collect_symbols(tree.root_node, source_bytes, language)
    errors: list[dict[str, Any]] = []
    if tree.root_node.has_error:
        _collect_errors(tree.root_node, source_bytes, errors)
    return {
        "language": language,
        "adapter": "tree-sitter",
        "confidence": "low" if errors else "high",
        "symbols": symbols,
        "imports": _collect_imports(tree.root_node, source_bytes, language),
        "parse_errors": errors,
    }


def outline_source(path: Path, source: str) -> dict[str, Any]:
    language = detect_language(path)
    if language is None:
        raise UnsupportedLanguageError(
            f"No code-intelligence adapter for suffix {path.suffix or '<none>'}; "
            "use file_read or regex_search instead."
        )
    if language == "python":
        return _outline_python(source, path.name)
    return _outline_tree_sitter(source, language)
