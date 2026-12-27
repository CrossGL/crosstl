"""``let (a, b) = (b, a);`` where a name of the pattern hides another variable of the function.

The names of a pattern are variables from the end of the statement on (Rust Reference, "let statements"), and each part
of the pattern becomes a declaration of its own in CrossGL. A name that the function declares more than once is
therefore bound to a new name first, and ``let a = cgl_a_1;`` hides the older variable as any ``let`` does.
"""

from __future__ import annotations

from ..common_ast import ASTNode
from .closure_calls import bound_names, function_bodies, nodes_below
from .RustAst import ArrayNode, LetNode, MatchStructPatternNode, TupleNode

__all__ = ["separate_pattern_names"]


def separate_pattern_names(program):
    """Give the variables of ``let`` patterns that hide another variable of their function names of their own."""
    for function in function_bodies(program):
        lets = [
            node
            for node in nodes_below(function.body)
            if isinstance(node, LetNode)
            and isinstance(node.name, (TupleNode, ArrayNode, MatchStructPatternNode))
            and node.else_body is None
        ]
        if not lets:
            continue
        names = [parameter.name for parameter in function.params or []]
        names += bound_names(function.body)
        repeated = {name for name in names if names.count(name) > 1 and name != "_"}
        added = {}
        for let in lets:
            fresh = {}
            let.name = _renamed(let.name, repeated, fresh, len(added))
            if fresh:
                added[id(let)] = [
                    LetNode(name, new, is_mutable=True) for name, new in fresh.items()
                ]
        if added:
            _insert(function.body, added, set())


def _renamed(pattern, repeated, fresh, count):
    """``pattern`` with new names for those in ``repeated``, which ``fresh`` gets."""
    if isinstance(pattern, str):
        if pattern not in repeated:
            return pattern
        return fresh.setdefault(pattern, f"cgl_{pattern}_{count + 1}")
    if isinstance(pattern, (TupleNode, ArrayNode)) and isinstance(
        pattern.elements, (list, tuple)
    ):
        pattern.elements = [
            _renamed(element, repeated, fresh, count) for element in pattern.elements
        ]
    elif isinstance(pattern, MatchStructPatternNode):
        pattern.fields = [
            (field, _renamed(element, repeated, fresh, count))
            for field, element in pattern.fields
        ]
    return pattern


def _insert(value, added, seen):
    if isinstance(value, (list, tuple)):
        if isinstance(value, list) and any(id(item) in added for item in value):
            value[:] = [
                part for item in value for part in (item, *added.get(id(item), ()))
            ]
        for item in value:
            _insert(item, added, seen)
    elif isinstance(value, ASTNode) and id(value) not in seen:
        seen.add(id(value))
        for item in vars(value).values():
            _insert(item, added, seen)
