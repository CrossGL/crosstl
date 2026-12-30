"""One exchange for the CUDA warp shuffles of a value in a row.

:mod:`.warp` writes a shuffle as a store, a barrier, a load from the slot of another lane and a second barrier. A matrix
instruction of a tensor core reads one register from eight lanes, and a prefix sum may read the same value from two.
The value does not change in between, so its slots stay right: the later shuffles only load::

    exchange[lane] = value;   barrier();
    T first = exchange[one];   T second = exchange[another];
    barrier();
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import (
    child_slots,
    clone,
    get_child,
    is_pure,
    iter_subtree_nodes,
    set_child,
)

__all__ = ["SharedExchanges"]


class _Exchange:
    def __init__(self, slots, value, store, opening, closing):
        self.slots, self.value = slots, value
        self.store, self.opening, self.closing = store, opening, closing


class SharedExchanges:
    """The exchanges of an entry point, by the statement that stores the value."""

    def __init__(self):
        self.stores = {}

    def add(self, slots, value, store, opening, closing):
        """Know the exchange that ``store`` starts. Only a local variable, ``value``, keeps its value for sure."""
        self.stores[id(store)] = _Exchange(slots, value, store, opening, closing)

    def join(self, statements, private):
        """``statements`` of one block with the exchanges of one value in a row joined.

        ``private`` holds the names of the variables that no other lane can reach.
        """
        if len(self.stores) < 2:
            return statements
        kept, dropped, last = [], set(), None
        for statement in statements:
            if id(statement) in dropped:
                continue
            found = self.stores.get(id(statement))
            if found is not None:
                if (
                    last is not None
                    and found.value is not None
                    and (found.slots, found.value) == (last.slots, last.value)
                ):
                    kept = [item for item in kept if item is not last.closing]
                    dropped.add(id(found.opening))
                    last.closing = found.closing
                    continue
                last = found
            elif last is not None and not (
                statement is last.opening
                or statement is last.closing
                or _keeps(statement, last.value, private)
            ):
                last = None
            kept.append(statement)
        return kept


def _keeps(statement, value, private):
    """Whether ``statement`` writes no memory that lanes share and not the variable ``value``."""
    if isinstance(statement, A.VariableNode):
        return (
            statement.name != value
            and set(statement.qualifiers or []) <= {"const"}
            and (statement.initial_value is None or _is_pure(statement.initial_value))
        )
    if isinstance(statement, A.ExpressionStatementNode):
        statement = statement.expression
    if not isinstance(statement, A.AssignmentNode) or statement.operator != "=":
        return False
    place = statement.target
    while isinstance(place, (A.MemberAccessNode, A.ArrayAccessNode)):
        if isinstance(place, A.MemberAccessNode):
            place = place.object_expr
        elif _is_pure(place.index_expr):
            place = place.array_expr
        else:
            return False
    return (
        isinstance(place, A.IdentifierNode)
        and place.name in private
        and place.name != value
        and _is_pure(statement.value)
    )


def _is_pure(value):
    """:func:`.rewrite.is_pure` that also knows choices, which :mod:`.warp` writes for lanes that stay in the group."""
    if isinstance(value, A.TernaryOpNode):
        parts = (value.condition, value.true_expr, value.false_expr)
        return all(_is_pure(part) for part in parts)
    choices = [
        node for node in iter_subtree_nodes(value) if isinstance(node, A.TernaryOpNode)
    ]
    if not all(_is_pure(choice) for choice in choices):
        return False
    if not choices:
        return is_pure(value)
    rest = clone(value)
    for node in list(iter_subtree_nodes(rest)):
        for field, key in list(child_slots(node)):
            if isinstance(get_child(node, field, key), A.TernaryOpNode):
                set_child(node, field, key, A.LiteralNode(0, A.PrimitiveType("int")))
    return is_pure(rest)
