"""Visibility of local integral constant bindings, answered by a sweep over source positions.

The Metal importer records every local ``constexpr`` integral constant, parameter and type alias of a translation unit
as a binding with a declaration position and the lexical scope it is visible in. Template materialization then asks,
for thousands of positions, which binding each name resolves to there. Scanning every binding for every question is
quadratic in the size of the unit, and on large kernels with many instantiations it dominates translation time.

:class:`IntegralBindingTable` keeps the bindings in the order they were declared and answers the same question with a
sweep. Each declaration, scope opening and scope closing only changes the answer for its own name. Between those
events the current bindings can be copied without searching their stacks again. Asking for an earlier position
restarts the sweep. Like a linear scan, the sweep selects each name's latest visible declaration, keeping the first
on a tie. If bindings were added out of declaration order or the mapping was edited directly,
:meth:`IntegralBindingTable.visible_at` returns ``None`` and the caller scans.
"""

import heapq
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _visible(binding: Any, position: int) -> bool:
    return binding.scope_start <= position < binding.scope_end


def _latest_visible(stack: List[Any], position: int) -> Optional[Any]:
    """The visible entry of ``stack`` (in declaration order) with the latest declaration, the first of equal ones."""
    index = len(stack) - 1
    while index >= 0 and not _visible(stack[index], position):
        index -= 1
    if index < 0:
        return None
    best = stack[index]
    declaration = best.declaration_position
    index -= 1
    while index >= 0 and stack[index].declaration_position == declaration:
        if _visible(stack[index], position):
            best = stack[index]
        index -= 1
    return best


class IntegralBindingTable(dict):
    """``name -> bindings in declaration order`` (tuples), with a sweep index for :meth:`visible_at`.

    Add bindings with :meth:`add`. Any other edit of the mapping disables the index, and queries then return ``None``.
    """

    def __init__(self, *, collecting: bool = False) -> None:
        super().__init__()
        self._collecting = collecting
        self._order: List[Tuple[int, Any]] = []
        self._name_index: Dict[str, int] = {}
        self._names: List[str] = []
        self._indexable = True
        self._reset_sweep()

    def _reset_sweep(self) -> None:
        self._cursor = 0
        self._position: Optional[int] = None
        self._stacks: Dict[int, List[Any]] = {}
        self._events: List[Tuple[int, int]] = []
        self._current: Dict[str, Any] = {}
        self._ordered = True

    def add(self, name: str, binding: Any) -> None:
        """Append ``binding`` to ``name``'s bindings; bindings must arrive in nondecreasing declaration order."""
        if (
            self._order
            and binding.declaration_position < self._order[-1][1].declaration_position
        ):
            self._indexable = False
        index = self._name_index.get(name)
        if index is None:
            index = self._name_index[name] = len(self._names)
            self._names.append(name)
        self._order.append((index, binding))
        if self._collecting:
            # A parameter can have thousands of declarations across kernel specializations.
            # While collecting, the sweep and its fallback only need iteration and indexing.
            dict.setdefault(self, name, []).append(binding)
        else:
            dict.__setitem__(self, name, dict.get(self, name, ()) + (binding,))

    def finish(self) -> None:
        """Freeze each sequence once before sharing the table with its readers."""
        if self._collecting:
            for name, bindings in self.items():
                dict.__setitem__(self, name, tuple(bindings))
            self._collecting = False

    def visible_at(
        self, position: int, names: Optional[Iterable[str]] = None
    ) -> Optional[Dict[str, Any]]:
        """For each name (all, or ``names`` in sorted order), the binding visible at ``position``.

        Returns ``None`` when the index cannot answer exactly; the caller then scans the bindings itself.
        """
        if not self._indexable:
            return None
        # Initializers pass a set of identifiers. A literal needs no lookup.
        if type(names) is set and not names:
            return {}
        if self._position is not None and position < self._position:
            # Don't rewind through thousands of declarations to look up a
            # name this source doesn't declare. Names may be an iterator.
            if names is not None:
                names = [name for name in names if name in self]
                if not names:
                    return {}
            self._reset_sweep()
        self._position = position
        self._advance(position)
        if names is not None:
            return {
                name: self._current[name]
                for name in sorted(names)
                if name in self._current
            }
        if not self._ordered:
            # A name that went out of scope and returned belongs at its original position.
            self._current = {
                name: self._current[name]
                for name in sorted(self._current, key=self._name_index.__getitem__)
            }
            self._ordered = True
        return self._current.copy()

    def _advance(self, position: int) -> None:
        order = self._order
        cursor = self._cursor
        count = len(order)
        changed = set()
        while cursor < count:
            index, binding = order[cursor]
            if binding.declaration_position > position:
                break
            cursor += 1
            # An earlier function may have finished before the first use.
            # Its locals cannot become visible until the next sweep.
            if binding.scope_end <= position:
                continue
            self._stacks.setdefault(index, []).append(binding)
            if binding.scope_start > position:
                heapq.heappush(self._events, (binding.scope_start, index))
            heapq.heappush(self._events, (binding.scope_end, index))
            changed.add(index)
        self._cursor = cursor
        while self._events and self._events[0][0] <= position:
            _, index = heapq.heappop(self._events)
            changed.add(index)
        if not changed:
            return
        for index in sorted(changed):
            stack = self._stacks.get(index, [])
            # Positions only grow within a sweep, so a closed scope stays closed.
            while stack and stack[-1].scope_end <= position:
                stack.pop()
            if not stack:
                self._stacks.pop(index, None)
            name = self._names[index]
            best = _latest_visible(stack, position) if stack else None
            if best is None:
                self._current.pop(name, None)
            else:
                if name not in self._current and self._current:
                    last = next(reversed(self._current))
                    if index < self._name_index[last]:
                        self._ordered = False
                self._current[name] = best

    def _disable_index(self) -> None:
        self._indexable = False

    def __setitem__(self, key, value) -> None:
        self._disable_index()
        super().__setitem__(key, value)

    def __delitem__(self, key) -> None:
        self._disable_index()
        super().__delitem__(key)

    def setdefault(self, key, default=None):
        self._disable_index()
        return super().setdefault(key, default)

    def update(self, *args, **kwargs) -> None:
        self._disable_index()
        super().update(*args, **kwargs)

    def pop(self, *args):
        self._disable_index()
        return super().pop(*args)

    def popitem(self):
        self._disable_index()
        return super().popitem()

    def clear(self) -> None:
        self._disable_index()
        super().clear()

    def __ior__(self, other):
        self._disable_index()
        return super().__ior__(other)


def indexed_visible_bindings(
    bindings: Any, position: int, names: Optional[Iterable[str]] = None
) -> Optional[Dict[str, Any]]:
    """``bindings.visible_at(position, names)`` for an :class:`IntegralBindingTable`, otherwise ``None``."""
    if isinstance(bindings, IntegralBindingTable):
        return bindings.visible_at(position, names)
    return None
