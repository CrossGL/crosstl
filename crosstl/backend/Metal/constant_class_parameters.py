"""Parameters whose type is a constant: ``Int<4> stride`` in a materialized function body.

::

    template <typename T, T v> struct integral_constant {
      static constexpr constant T value = v;
      using value_type = T;
      constexpr operator value_type() const { return value; }
    };
    template <int v> using Int = integral_constant<int, v>;

    void load(const device float* src, Int<4> stride) { src += stride; ... src[2 * stride] ... }

An object of such a class holds nothing: its conversion function returns the value that its type names. An operator, a
subscript or a cast that takes one calls that function ([over.match.oper], [class.conv.fct]), so it reads the value.
The class is recognized by its form, whatever its name. An argument of another function keeps the parameter, since the
callee may take the class.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["read_constant_class_parameters"]

_CLASS_TEMPLATE = re.compile(
    r"\btemplate\s*<\s*(?:typename|class)\s+(?P<type>[A-Za-z_]\w*)\s*,\s*(?P=type)\s+(?P<value>[A-Za-z_]\w*)\s*>\s*"
    r"(?:struct|class)\s+(?P<name>[A-Za-z_]\w*)\s*\{"
)
_QUALIFIED_NAME = r"(?:::\s*)?(?:[A-Za-z_]\w*\s*::\s*)*[A-Za-z_]\w*"
_USING = re.compile(rf"\busing\s+({_QUALIFIED_NAME})\s*;")
_TYPE_DECLARATION = re.compile(
    r"\b(?:using\s+([A-Za-z_]\w*)\s*=|(?:struct|class)\s+([A-Za-z_]\w*)\s*(?=[{;:]))"
)
_ALIAS_TEMPLATE = re.compile(
    r"\btemplate\s*<\s*(?P<type>[A-Za-z_]\w*)\s+(?P<value>[A-Za-z_]\w*)\s*>\s*using\s+(?P<name>[A-Za-z_]\w*)\s*=\s*"
    rf"(?P<target>{_QUALIFIED_NAME})\s*<\s*(?P=type)\s*,\s*(?P=value)\s*>\s*;"
)
_TEMPLATE_ID = re.compile(
    rf"(?:const\s+)?(?:thread\s+)?(?P<name>{_QUALIFIED_NAME})\s*<(?P<arguments>[^<>]*)>\s*&?"
)
_INTEGER = re.compile(r"\(?\s*(?P<number>-?\s*\d+)\s*\)?")
_SCALARS = frozenset(
    "bool char uchar short ushort int uint long ulong size_t ptrdiff_t half float bfloat "
    "int8_t uint8_t int16_t uint16_t int32_t uint32_t int64_t uint64_t".split()
)
_OPERATOR_BEFORE = re.compile(r"(?:[-+*/%<>=!|^?:\[~]|&&|[\w)\]]\s*&)$")
_OPERATOR_AFTER = re.compile(r"[-+*/%<>=!|^?:&\]]")
_UNEVALUATED = re.compile(r"\b(?:decltype|sizeof|alignof)\s*\(\s*$")
_CAST = re.compile(
    r"(?:\bstatic_cast\s*<\s*(?P<target>[A-Za-z_]\w*)\s*>|\b(?P<type>[A-Za-z_]\w*))\s*\(\s*$"
)
_DEDUCED = re.compile(r"\bauto\s*(?:&&?\s*)?[A-Za-z_]\w*\s*=\s*$")


def _class_templates(preprocessor: Any, code: str) -> set[tuple[str, int]]:
    """The class templates that hold their second argument as a value and convert to it."""

    found = set()
    for match in _CLASS_TEMPLATE.finditer(code):
        end = preprocessor._find_matching_delimiter(code, match.end() - 1, "{", "}")
        if end is None:
            continue
        kind, value = re.escape(match["type"]), re.escape(match["value"])
        body = code[match.end() : end]
        member = re.search(
            rf"\bstatic\b(?=[^;]*\bconstexpr\b)[^;=]*\b{kind}\s+([A-Za-z_]\w*)\s*=\s*{value}\s*;",
            body,
        )
        if member is None:
            continue
        kinds = {kind} | {
            re.escape(alias)
            for alias in re.findall(rf"\busing\s+([A-Za-z_]\w*)\s*=\s*{kind}\s*;", body)
        }
        if re.search(
            rf"\boperator\s+(?:{'|'.join(sorted(kinds))})\s*\(\s*\)\s*const\b[^{{;]*"
            rf"\{{\s*return\s+(?:{value}|{re.escape(member[1])})\s*;\s*\}}",
            body,
        ):
            found.add((match["name"], match.start()))
    return found


class _ConstantClasses:
    """Reads the value that a type such as ``Int<4>`` or ``integral_constant<int, 4>`` holds."""

    def __init__(self, preprocessor: Any, code: str, masked: str):
        self._templates: set[str] = set()
        matches = _class_templates(preprocessor, masked)
        if not matches:
            return
        self._preprocessor = preprocessor
        self._visibility = preprocessor._metal_namespace_visibility(code)
        self._spans = list(self._visibility.namespace_spans)
        self._templates = {
            self._qualified(name, position) for name, position in matches
        }
        aliases = list(_ALIAS_TEMPLATE.finditer(masked))
        names = {name for name, _ in matches} | {alias["name"] for alias in aliases}
        # Include ordinary templates in lookup. A nearer Float<N> alias or
        # data-bearing class may hide a constant with the same spelling.
        # Index each visible spelling by declaration position and the
        # fully qualified type it denotes, including using-declarations.
        self._declarations: dict[str, dict[str, tuple[int, str]]] = {}
        scopes = preprocessor._find_lexical_brace_scopes(code)
        namespace_scopes = {(start, end) for start, end, _ in self._spans}
        namespace_scopes.add((0, len(code)))

        def at_namespace_scope(position):
            return (
                preprocessor._innermost_lexical_scope(scopes, position, len(code))
                in namespace_scopes
            )

        for declaration in _TYPE_DECLARATION.finditer(masked):
            name = declaration[1] or declaration[2]
            if name in names and at_namespace_scope(declaration.start()):
                qualified = self._qualified(name, declaration.start())
                self._declarations.setdefault(name, {}).setdefault(
                    qualified, (declaration.start(), qualified)
                )
        # A using-declaration introduces the name in its own namespace,
        # including when that namespace is reopened later in the file.
        for directive in _USING.finditer(masked):
            name = directive[1].split("::")[-1].strip()
            if name not in names or not at_namespace_scope(directive.start()):
                continue
            target = self._resolve(directive[1], directive.start())
            if target is not None:
                local = self._qualified(name, directive.start())
                self._declarations[name].setdefault(local, (directive.start(), target))
        self._aliases = {
            self._qualified(alias["name"], alias.start()): alias["type"]
            for alias in aliases
            if at_namespace_scope(alias.start())
            and self._resolve(alias["target"], alias.start()) in self._templates
        }

    def _qualified(self, name: str, position: int) -> str:
        namespace = self._preprocessor._namespace_at(self._spans, position)
        return f"{namespace}::{name}" if namespace else name

    def _resolve(self, reference: str, position: int, home: str = "") -> str | None:
        pre = self._preprocessor
        reference = re.sub(r"\s*::\s*", "::", reference)
        candidates = self._declarations.get(reference.split("::")[-1])
        if not candidates:
            return None
        namespace = home or pre._namespace_at(self._spans, position)
        for name in pre._metal_namespace_reference_candidates(
            reference, namespace, globally_qualified=reference.startswith("::")
        ):
            declaration = candidates.get(name)
            if declaration is not None and declaration[0] <= position:
                return declaration[1]
        if "::" in reference:
            return None
        imported = {
            target
            for name, (start, target) in candidates.items()
            if start <= position
            and pre._metal_namespace_declaration_visible(
                name.rpartition("::")[0], None, position, self._visibility
            )
        }
        return next(iter(imported)) if len(imported) == 1 else None

    def __bool__(self) -> bool:
        return bool(self._templates)

    def value(self, declared: str, function: Any) -> str | None:
        """The value of ``declared`` as an expression of its type, or ``None`` when it is no such class."""

        match = _TEMPLATE_ID.fullmatch(declared.strip())
        if match is None:
            return None
        pre = self._preprocessor
        home = pre.lowered_member_namespaces.get(
            function.name
        ) or pre._materialized_function_namespaces.get(function.name, "")
        name = self._resolve(match["name"], function.body_span[0], home)
        arguments = [argument.strip() for argument in match["arguments"].split(",")]
        if name in self._aliases and len(arguments) == 1:
            kind, text = self._aliases[name], arguments[0]
        elif name in self._templates and len(arguments) == 2:
            kind, text = arguments
        else:
            return None
        if kind == "bool":
            return {"true": "true", "false": "false", "1": "true", "0": "false"}.get(
                text
            )
        number = _INTEGER.fullmatch(text)
        if number is None or kind not in _SCALARS:
            return None
        digits = re.sub(r"\s+", "", number["number"])
        if kind != "int":
            return f"{kind}({digits})"
        return f"({digits})" if digits.startswith("-") else digits


def _reads_value(masked: str, start: int, end: int) -> bool:
    """Whether the operand at ``start`` stands where its class converts to the value."""

    while True:
        before, after = masked[:start].rstrip(), masked[end:].lstrip()
        if not (before.endswith("(") and after.startswith(")")):
            break
        cast = _CAST.search(before)
        if cast is not None and (cast["target"] or cast["type"]) in _SCALARS:
            return True
        if re.search(r"[\w>\]]\s*\($", before):
            return False
        # `(stride)`, only grouped.
        start, end = len(before) - 1, len(masked) - len(after) + 1
    if _DEDUCED.search(before) and after.startswith(";"):
        return False
    return bool(
        _OPERATOR_BEFORE.search(before)
        or (_OPERATOR_AFTER.match(after) and not after.startswith("->"))
    )


def read_constant_class_parameters(preprocessor: Any, code: str) -> str:
    """``code`` with the operands that are parameters of such a class in concrete functions replaced by their values."""

    if "operator" not in code or "constexpr" not in code:
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    classes = _ConstantClasses(preprocessor, code, masked)
    if not classes:
        return code
    replacements: list[tuple[int, int, str]] = []
    for function in preprocessor._find_non_template_function_definitions(
        code, preprocessor._find_template_declaration_spans(code)
    ):
        start, end = function.body_span
        header = code[function.span[0] : start - 1]
        span = preprocessor._function_parameter_list_span(header)
        if span is None or "<" not in header[span[0] : span[1]]:
            continue
        parameters = header[span[0] + 1 : span[1]]
        body = masked[start:end]
        hidden: set[str] | None = None
        for name, declared in zip(
            preprocessor._parameter_identifier_names(parameters),
            preprocessor._parameter_declared_types(parameters),
        ):
            value = classes.value(declared, function)
            if value is None or re.search(rf"\b{name}\b", body) is None:
                continue
            if hidden is None:
                hidden = preprocessor._local_variable_names(code[start:end])
            if name in hidden or preprocessor._lambda_binds_identifier(body, name):
                continue
            for use in re.finditer(rf"(?<![\w.])(?<!->)(?<!::){name}\b", body):
                if _UNEVALUATED.search(body, 0, use.start()):
                    continue
                if _reads_value(body, use.start(), use.end()):
                    replacements.append((start + use.start(), start + use.end(), value))
    return preprocessor._apply_text_replacements(code, replacements)
