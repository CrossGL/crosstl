"""Values that a pass keeps for single nodes of the syntax tree.

``id(node)`` alone names a node only while it lives. Structures leave the program while it is converted, and a node made
afterwards can get the address of a member that is gone. A table that knew only the address gave the new node the old
member's type: ``float value;`` for a local of type ``complex_t_half`` in one run, and the right type in the next.
:class:`NodeTable` keeps its nodes alive.
"""

from __future__ import annotations

from typing import Any

__all__ = ["NodeTable"]


class NodeTable:
    """A mapping from nodes, compared by identity, to values."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[Any, Any]] = {}

    def __setitem__(self, node: Any, value: Any) -> None:
        self._entries[id(node)] = (node, value)

    def get(self, node: Any, default: Any = None) -> Any:
        entry = self._entries.get(id(node))
        return default if entry is None else entry[1]
