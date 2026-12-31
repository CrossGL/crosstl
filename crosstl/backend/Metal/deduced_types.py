"""Write out the types that a Metal function leaves to the compiler.

Later steps read declarations as text: a call becomes the function of its template arguments, a member call finds the
structure of its receiver. ``auto`` and ``decltype`` name no type there, so :func:`write_deduced_types` replaces them in
the functions that are not templates, where every type is known:

- ``decltype(variable)`` is the type the variable was declared with ([dcl.type.decltype]/1.3). It can be a template
  argument (``scale<typename decltype(tile)::element>(...)``), and the function of a lambda has a reference in the
  place of a captured variable.
- The result ``auto`` of a function is the type of the values it returns ([dcl.spec.auto]/2).
- ``auto tile = make(...);`` declares a structure when ``make`` returns one ([dcl.type.auto.deduct]). Only a variable
  whose member functions are called needs that.

A type that is not known is left as it is, for the importer's typed refusal.
"""

from __future__ import annotations

import re
from functools import cached_property
from typing import Any, Iterator

from .functional_cast_types import functional_cast_type
from .local_decltypes import complete_declared_type
from .local_scope_declarations import visible_declarations

__all__ = ["Unit", "write_deduced_types"]

# The importer reads a declaration, ``decltype(count) other``, by itself.
_DECLTYPE = re.compile(
    r"(?<![\w:.])decltype\s*\(\s*(?P<name>[A-Za-z_]\w*)\s*\)(?!\s*[A-Za-z_])"
)
_RESULT = re.compile(
    r"\bauto(?=\s+(?:[A-Za-z_]\w*\s*::\s*)*[A-Za-z_]\w*\s*\([^{}]*\)\s*\Z)"
)
_OBJECT = re.compile(r"\bauto(?=\s+(?P<name>[A-Za-z_]\w*)\s*=(?!=))")

Edit = "tuple[int, int, str]"


class Unit:
    """One version of a translation unit, and the types of the expressions in the functions where ``pattern`` occurs."""

    def __init__(self, preprocessor: Any, code: str, pattern: Any):
        self.preprocessor = preprocessor
        self.code = code
        self.pattern = pattern
        self.masked = preprocessor._mask_comments_and_literals(code)
        # The functions with an expression that needs a type, or none for all that hold ``pattern``.
        self.read: set[tuple[int, int]] = set()

    @cached_property
    def template_spans(self) -> Any:
        return self.preprocessor._find_template_declaration_spans(self.code)

    def functions(self) -> Iterator[tuple[int, int, int]]:
        """``(start, body, end)`` of the functions that are not templates and hold ``pattern``."""
        for function in self._definitions:
            start, end = function.span
            if self.pattern.search(self.masked, start, end):
                yield start, function.body_span[0], end

    @cached_property
    def _definitions(self) -> Any:
        return self.preprocessor._find_non_template_function_definitions(
            self.code, self.template_spans
        )

    @cached_property
    def _untyped_spans(self) -> list[tuple[int, int]]:
        """The spans whose local variables no expression that needs a type can read.

        A large library calls few functions with a deduced type, and the locals of thousands of kernels take long.
        """
        read = self.read or {(start, end) for start, _body, end in self.functions()}
        return sorted(
            [
                *self.template_spans,
                *(
                    function.body_span
                    for function in self._definitions
                    if function.span not in read
                ),
            ]
        )

    @cached_property
    def context(self) -> Any:
        return self.preprocessor._reachability_type_context(
            self.code,
            self._untyped_spans,
            self.preprocessor._find_concrete_struct_definitions(self.code),
            self.preprocessor._find_template_structs(self.code),
        )

    def type_of(self, expression: str, position: int) -> str | None:
        """The type of ``expression`` as a statement at ``position`` would have it."""
        preprocessor, context = self.preprocessor, self.context
        with preprocessor._call_result_scope.active(self.code):
            found = preprocessor._infer_argument_type(
                expression,
                *preprocessor._lazy_variable_type_views_at(
                    self.code,
                    context.buffer_element_types,
                    context.local_variable_types,
                    position,
                ),
                preprocessor._lazy_struct_field_types_at(
                    context.receiver_variable_types, context.structs_by_name, position
                ),
                context.structs_by_name,
            )
        return None if found is None else str(found)

    def lambdas(self, start: int, body: int, end: int) -> list:
        """The lambda expressions in the function at ``start``, with positions in the function's text."""
        from .local_lambdas import _lambda_expressions

        text = self.masked[start:end]
        return [*_lambda_expressions(text, text, body - start)]


def write_deduced_types(preprocessor: Any, code: str) -> str:
    """Replace ``auto`` and ``decltype`` where the module's docstring says so."""
    for pattern, edits_of in (
        (_DECLTYPE, _variable_types),
        (re.compile(r"\bauto\s+[A-Za-z_][\w:]*\s*\("), _result_types),
        (_OBJECT, _object_types),
    ):
        # A type can depend on another one that is written first: a function that returns a call of the next one.
        while pattern.search(code):
            edits = [*edits_of(Unit(preprocessor, code, pattern))]
            if not edits:
                break
            # A parameter that only ``decltype(tag)::value`` names is not one the author left unused.
            edits += preprocessor._preserve_rewritten_function_parameter_usage(
                code, edits, preprocessor._find_template_declaration_spans(code), edits
            )
            for start, end, written in sorted(edits, reverse=True):
                code = code[:start] + written + code[end:]
    return code


def _variable_types(unit: Unit) -> Iterator[Edit]:
    for start, body, end in unit.functions():
        text = unit.masked[start:end]
        lambdas = None
        for match in _DECLTYPE.finditer(text, body - start):
            name, position = match["name"], match.start()
            if lambdas is None:
                lambdas = unit.lambdas(start, body, end)
            if any(
                each.unsupported_attribute or _declares(each, name)
                for each in lambdas
                if each.start < position < each.end
            ):
                continue
            visible = visible_declarations(text, body - start, position)
            variable = visible.get(name)
            if variable is None or variable.kind == "definition":
                continue
            written = f"{variable.type_text}{variable.pointer}"
            if written == "auto":
                written = unit.type_of(name, start + position)
            written = complete_declared_type(written, variable.extents)
            if written is None:
                continue
            # An alias in an inner block can give the names in the type another meaning.
            before = visible_declarations(text, body - start, variable.position)
            if all(
                visible.get(token) == before.get(token)
                for token in re.findall(r"[A-Za-z_]\w*", written)
            ):
                yield start + position, start + match.end(), written


def _declares(expression: Any, name: str) -> bool:
    """Whether a lambda has a parameter ``name`` or a capture of that name with an initializer."""
    from .local_lambdas import _parameter_declarations

    return bool(re.search(rf"(?<!\w){name}\s*=", expression.captures)) or name in {
        each.name for each in _parameter_declarations(expression.parameters)
    }


def _result_types(unit: Unit) -> Iterator[Edit]:
    for start, body, end in unit.functions():
        result = _RESULT.search(unit.masked[start : body - 1])
        if result is None:
            continue
        text = unit.masked[start:end]
        for inner in unit.lambdas(start, body, end):
            blank = " " * (inner.end - inner.start)
            text = text[: inner.start] + blank + text[inner.end :]
        types = {
            _returned_type(unit, start, match, text)
            for match in re.finditer(r"\breturn\b(?=([^;]*);)", text)
        }
        if len(types) < 2 and None not in types:
            written = types.pop() if types else "void"
            yield start + result.start(), start + result.end(), written


def _returned_type(unit: Unit, start: int, match: Any, text: str) -> str | None:
    if not match[1].strip():
        return "void"
    value = unit.code[start + match.start(1) : start + match.end(1)].strip()
    return unit.type_of(value, start + match.start())


def _object_types(unit: Unit) -> Iterator[Edit]:
    objects = []
    for start, body, end in unit.functions():
        for match in _OBJECT.finditer(unit.masked, body, end):
            name = match["name"]
            # ``size.x < limit`` calls nothing.
            if not re.search(
                rf"(?<![\w.]){name}\s*\.\s*(?:template\s+)?\w+\s*"
                r"(?:\(|<[^;{}]*>\s*\()",
                unit.masked[match.end() : end],
            ):
                continue
            equals = unit.masked.index("=", match.end())
            value = unit.code[equals + 1 : unit.masked.index(";", equals)].strip()
            if functional_cast_type(unit.preprocessor, value) is None:
                objects.append((match, value))
                unit.read.add((start, end))
    for match, value in objects:
        found = unit.type_of(value, match.start())
        if found in unit.context.structs_by_name:
            yield match.start(), match.end(), found
