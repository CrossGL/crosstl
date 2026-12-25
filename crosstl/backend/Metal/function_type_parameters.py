"""Overloads of function templates that differ in the type of a function they take as a template argument.

::

    typedef void (row_t)(Args args, device float* out, uint i);
    typedef void (shared_row_t)(Args args, device float* out, threadgroup float* shared, uint i);
    template <row_t row> void run(...) { row(args, out, i); }
    template <shared_row_t row> void run(...) { row(args, out, shared, i); }

``run<sum>(...)`` calls the overload whose template parameter can have the type of ``sum`` ([temp.arg.nontype]). The
number of parameters of ``sum`` decides; where it does not leave one overload, none is chosen here.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

__all__ = ["FunctionTypeOverloads"]

_FUNCTION_TYPE = re.compile(
    r"\btypedef\b[^;(){}]*\(\s*[*&]?\s*(?P<typedef>[A-Za-z_]\w*)\s*\)\s*(?P<open>\()"
    r"|\busing\s+(?P<alias>[A-Za-z_]\w*)\s*=[^;(){}]*(?:\(\s*[*&]\s*\)\s*)?(?P<alias_open>\()"
)
_FUNCTION_NAME = re.compile(r"&?\s*(?:[A-Za-z_]\w*\s*::\s*)*([A-Za-z_]\w*)\s*(?:<|\Z)")


class FunctionTypeOverloads:
    """The overload sets among ``templates`` that function types tell apart, by name."""

    def __init__(self, preprocessor: Any, code: str, templates: Iterable[Any]):
        self._preprocessor = preprocessor
        self._code = code
        self._templates = list(templates)
        self._functions: dict[str, set[int]] | None = None
        types = {
            template_type
            for template in self._templates
            for template_type in template.template_parameter_types.values()
        }
        self._types = self._function_types(types) if types else {}
        by_name: dict[str, list[Any]] = {}
        for template in self._templates if self._types else ():
            by_name.setdefault(template.name, []).append(template)
        self.by_name = {
            name: overloads
            for name, overloads in by_name.items()
            if len(overloads) > 1
            and all(
                any(
                    template_type in self._types
                    for template_type in template.template_parameter_types.values()
                )
                for template in overloads
            )
        }

    def select(self, name: str, arguments: Sequence[str]) -> Any | None:
        """The overload of ``name`` that can take the functions ``arguments`` names, if there is just one."""
        counts = [self._argument_counts(argument) for argument in arguments]
        accepting = [
            template
            for template in self.by_name[name]
            if all(
                self._types.get(template.template_parameter_types.get(parameter))
                in (None, *expected)
                for parameter, expected in zip(template.template_parameters, counts)
            )
        ]
        return accepting[0] if len(accepting) == 1 else None

    def _count(self, text: str | None) -> int:
        text = (text or "").strip()
        if text in ("", "void"):
            return 0
        return len(self._preprocessor._split_top_level_commas(text))

    def _function_types(self, names: set[str]) -> dict[str, int]:
        found: dict[str, int] = {}
        for match in _FUNCTION_TYPE.finditer(self._code):
            name = match.group("typedef") or match.group("alias")
            opening = match.start("open" if match.group("typedef") else "alias_open")
            close = self._preprocessor._find_matching_delimiter(
                self._code, opening, "(", ")"
            )
            if name in names and close is not None:
                found[name] = self._count(self._code[opening + 1 : close])
        return found

    def _argument_counts(self, argument: str) -> set[int]:
        """The numbers of parameters of the functions that ``argument``, such as ``sum<half>``, names."""
        if self._functions is None:
            self._functions = {}
            for template in self._templates:
                self._functions.setdefault(template.name, set()).add(
                    self._count(
                        self._preprocessor._template_function_parameter_text(template)
                    )
                )
            for function in self._preprocessor._find_non_template_function_definitions(
                self._code,
                self._preprocessor._find_template_declaration_spans(self._code),
            ):
                header = self._code[function.span[0] : function.body_span[0] - 1]
                span = self._preprocessor._function_parameter_list_span(header)
                if span is not None:
                    self._functions.setdefault(function.name, set()).add(
                        self._count(header[span[0] + 1 : span[1]])
                    )
        match = _FUNCTION_NAME.match(argument.strip())
        return self._functions.get(match.group(1), set()) if match else set()
