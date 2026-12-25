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
_ALIAS_TEMPLATE = re.compile(
    r"\btemplate\s*<\s*(?P<type>[A-Za-z_]\w*)\s+(?P<value>[A-Za-z_]\w*)\s*>\s*using\s+(?P<name>[A-Za-z_]\w*)\s*=\s*"
    r"(?:[A-Za-z_]\w*\s*::\s*)*(?P<target>[A-Za-z_]\w*)\s*<\s*(?P=type)\s*,\s*(?P=value)\s*>\s*;"
)
_TEMPLATE_ID = re.compile(
    r"(?:const\s+)?(?:thread\s+)?(?:[A-Za-z_]\w*\s*::\s*)*(?P<name>[A-Za-z_]\w*)\s*<(?P<arguments>[^<>]*)>\s*&?"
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


def _class_templates(preprocessor: Any, code: str) -> set[str]:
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
            found.add(match["name"])
    return found


class _ConstantClasses:
    """Reads the value that a type such as ``Int<4>`` or ``integral_constant<int, 4>`` holds."""

    def __init__(self, preprocessor: Any, code: str):
        self._templates = _class_templates(preprocessor, code)
        self._aliases = {
            match["name"]: match["type"]
            for match in _ALIAS_TEMPLATE.finditer(code)
            if match["target"] in self._templates
        }

    def __bool__(self) -> bool:
        return bool(self._templates)

    def value(self, declared: str) -> str | None:
        """The value of ``declared`` as an expression of its type, or ``None`` when it is no such class."""

        match = _TEMPLATE_ID.fullmatch(declared.strip())
        if match is None:
            return None
        arguments = [argument.strip() for argument in match["arguments"].split(",")]
        if match["name"] in self._aliases and len(arguments) == 1:
            kind, text = self._aliases[match["name"]], arguments[0]
        elif match["name"] in self._templates and len(arguments) == 2:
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
    classes = _ConstantClasses(preprocessor, masked)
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
            value = classes.value(declared)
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
