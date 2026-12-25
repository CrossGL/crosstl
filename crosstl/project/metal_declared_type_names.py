"""Names that a Metal source declares as types, for telling them from template parameters left without an argument.

Materialized source should name no template parameter any more. A leftover one is found by its declaration, or by its
spelling, for a template that another file declares: up to three characters (``T``, ``Op``), or a final ``T``
(``IdxT``). Ordinary types are spelled like that too::

    typedef struct { float3 origin; float3 direction; } Ray;
    using UINT = uint;
    enum Dir { Up, Down };

A name that is declared as a type where it is used needs no template argument.
"""

from __future__ import annotations

import re
from functools import cached_property
from typing import Any, Sequence

__all__ = ["DeclaredTypeNames"]

_DECLARATION_RE = re.compile(
    r"\b(?:using\s+(?P<alias>[A-Za-z_]\w*)\s*=|enum\s+(?:(?:class|struct)\s+)?(?P<enum>[A-Za-z_]\w*)|(?P<typedef>typedef)\b)"
)
# The name a typedef declarator declares: ``V``, ``*V``, ``V[4]``.
_DECLARATOR_NAME_RE = re.compile(r"([A-Za-z_]\w*)\s*(?:\[[^\[\]]*\]\s*)*$")


class DeclaredTypeNames:
    """The typedef names, aliases and enumerations of ``source``, by the scope that declares them."""

    def __init__(
        self,
        preprocessor: Any,
        source: str,
        code: str,
        template_spans: Sequence[tuple[int, int]],
    ):
        self._preprocessor = preprocessor
        self._source = source
        # ``source`` with comments and literals blanked, at the same offsets.
        self._code = code
        self._template_spans = template_spans

    def declares(self, name: str, position: int) -> bool:
        """Whether ``name`` is one of these types in a scope that holds ``position``, or in a namespace."""
        return any(
            scope is None or scope[0] <= position < scope[1]
            for scope in self._scopes_by_name.get(name, ())
        )

    @cached_property
    def _scopes_by_name(self) -> dict[str, list[tuple[int, int] | None]]:
        scopes: dict[str, list[tuple[int, int] | None]] = {}
        for match in _DECLARATION_RE.finditer(self._code):
            position = match.start()
            if (
                self._preprocessor._containing_span(position, self._template_spans)
                is not None
            ):
                continue
            names = (
                self._typedef_names(match.end())
                if match["typedef"]
                else [match["alias"] or match["enum"]]
            )
            for name in names:
                scopes.setdefault(name, []).append(self._scope_at(position))
        return scopes

    def declares_constant(self, name: str) -> bool:
        """Whether ``name`` is a constant at namespace scope, as ``TILE`` in ``threadgroup T tile[TILE][TILE]``."""
        return any(
            self._scope_at(match.start("name")) in (None, (0, len(self._source)))
            and self._preprocessor._containing_span(match.start(), self._template_spans)
            is None
            for match in re.finditer(
                rf"\b(?:constant|constexpr|const)\s+[\w:\s]*?\b(?P<name>{re.escape(name)})\s*[={{]",
                self._code,
            )
        )

    def _typedef_names(self, start: int) -> list[str]:
        code = self._code
        end = code.find(";", start)
        opening = code.find("{", start, end)
        if opening != -1:
            closing = self._preprocessor._find_matching_brace(code, opening)
            if closing is None:
                return []
            start, end = closing, code.find(";", closing)
        if end == -1:
            return []
        names = []
        for declarator in self._preprocessor._split_top_level_commas(code[start:end]):
            match = _DECLARATOR_NAME_RE.search(declarator)
            if match is not None:
                names.append(match[1])
        return names

    def _scope_at(self, position: int) -> tuple[int, int] | None:
        """The innermost block around ``position``, or None at namespace scope."""
        scope = self._preprocessor._innermost_lexical_scope(
            self._preprocessor._find_lexical_brace_scopes(self._source),
            position,
            len(self._source),
        )
        return None if scope in self._namespace_scopes else scope

    @cached_property
    def _namespace_scopes(self) -> set[tuple[int, int]]:
        namespaces = self._preprocessor._find_namespace_spans(self._source)
        return {(start, end) for start, end, _name in namespaces}
