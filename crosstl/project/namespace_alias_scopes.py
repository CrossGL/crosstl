"""Visibility of namespace-scoped Metal type aliases in reopened namespace definitions.

A namespace may be defined in several blocks, and a name declared in one block is visible in every later block of
the same namespace and of the namespaces nested in it (C++ [namespace.def], [basic.lookup.unqual]). The Metal
importer appends concrete template specializations inside reopened definitions of the template's namespace, so a
block-scoped alias inliner must also replace an alias's uses in those later blocks.

Block spans are ``(open, close + 1)`` brace offsets, and namespace spans are ``(open + 1, close, name)`` as the
Metal preprocessor reports them.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from typing import Any, Iterator, Mapping, Sequence

__all__ = [
    "AliasScopes",
    "alias_visible_at",
    "alias_visible_in_scope",
    "reopened_namespace_scopes",
]


def reopened_namespace_scopes(
    scope_span: tuple[int, int],
    declaration_end: int,
    namespace_spans: Sequence[tuple[int, int, str]],
) -> tuple[tuple[int, int], ...]:
    """Later blocks of the namespace whose body is ``scope_span``, as block spans in source order."""

    names = [
        name
        for start, end, name in namespace_spans
        if start == scope_span[0] + 1 and end == scope_span[1] - 1
    ]
    if not names or not names[0]:
        return ()
    namespace = names[0]
    nested = namespace + "::"
    return tuple(
        sorted(
            (start - 1, end + 1)
            for start, end, name in namespace_spans
            if start > declaration_end
            and (name == namespace or name.startswith(nested))
        )
    )


def alias_visible_at(alias: Mapping[str, Any], position: int) -> bool:
    """Whether an unqualified use at ``position`` names ``alias``."""

    if int(alias["end"]) <= position < int(alias["scope_end"]):
        return True
    return any(
        start < position < end for start, end in alias.get("reopened_scopes", ())
    )


def alias_visible_in_scope(
    alias: Mapping[str, Any], position: int, scope_end: int
) -> bool:
    """Whether ``alias`` is visible throughout the block that ends at ``scope_end`` and contains ``position``."""

    if int(alias["end"]) <= position and int(alias["scope_end"]) >= scope_end:
        return True
    return any(
        start < position and end >= scope_end
        for start, end in alias.get("reopened_scopes", ())
    )


class AliasScopes:
    """The aliases of a source by the block that declares them, found from a position without reading them all.

    ``block_spans`` are the brace blocks of the source, which nest. An alias is visible in its own block and in the
    ones inside it, and in each later block of its namespace, so a position sees the aliases of the blocks around it.
    """

    def __init__(self, block_spans: Sequence[tuple[int, int]]):
        self.aliases: list[Mapping[str, Any]] = []
        self._spans = sorted(block_spans)
        self._starts = [start for start, _end in self._spans]
        self._around: list[int] = []
        open_blocks: list[int] = []
        for index, (start, _end) in enumerate(self._spans):
            while open_blocks and self._spans[open_blocks[-1]][1] <= start:
                open_blocks.pop()
            self._around.append(open_blocks[-1] if open_blocks else -1)
            open_blocks.append(index)
        self._declared: dict[Any, dict[str, list[int]]] = defaultdict(dict)

    def blocks(self, position: int) -> Iterator[tuple[int, int]]:
        """The blocks around ``position``, innermost first."""
        index = bisect_left(self._starts, position) - 1
        while index >= 0:
            span = self._spans[index]
            if position < span[1]:
                yield span
            index = self._around[index]

    def block(self, position: int) -> tuple[int, int] | None:
        """The innermost block around ``position``."""
        return next(self.blocks(position), None)

    def add(self, alias: Mapping[str, Any], block: tuple[int, int]) -> None:
        """Record ``alias``, declared in ``block``."""
        index = len(self.aliases)
        self.aliases.append(alias)
        for span in {block, *alias.get("reopened_scopes", ())}:
            named = self._declared[span]
            named.setdefault(str(alias["name"]), []).append(index)

    def named(self, name: str, position: int) -> list[Mapping[str, Any]]:
        """The aliases called ``name`` that a use at ``position`` can mean, in source order."""
        found = {
            index
            for block in self.blocks(position)
            for index in self._declared.get(block, {}).get(name, ())
        }
        return [
            self.aliases[index]
            for index in sorted(found)
            if alias_visible_at(self.aliases[index], position)
        ]

    def types(self, position: int) -> dict[str, str]:
        """The type of each alias that is visible throughout the innermost block around ``position``."""
        block = self.block(position)
        if block is None:
            return {}
        found = {
            index
            for around in self.blocks(position)
            for indices in self._declared.get(around, {}).values()
            for index in indices
        }
        return {
            str(alias["name"]): str(alias["type"])
            for alias in (self.aliases[index] for index in sorted(found))
            if alias_visible_in_scope(alias, position, block[1])
        }
