"""The structure that ``Pair<float, 2>`` names: the generic structure with its arguments in the types of the members."""

from __future__ import annotations

import copy

from .. import ast as A

__all__ = ["structure_instance"]

_SKIPPED = frozenset({"parent", "annotations", "source_location"})


def structure_instance(struct, arguments, name):
    """A copy of the generic ``struct`` called ``name`` with ``arguments`` for its parameters, or ``None``."""
    parameters = [str(getattr(p, "name", p)) for p in struct.generic_params]
    if len(parameters) != len(arguments):
        return None
    bound = dict(zip(parameters, arguments))
    instance = copy.copy(struct)
    instance.name = name
    instance.generic_params = []
    instance.members = []
    for member in struct.members:
        concrete = copy.copy(member)
        concrete.member_type = _concrete(member.member_type, bound)
        instance.members.append(concrete)
    return instance


def _concrete(node, bound):
    """``node``, a type or the size of an array, with the parameters in it replaced."""
    if isinstance(node, list):
        return [_concrete(item, bound) for item in node]
    if not isinstance(node, (A.TypeNode, A.ExpressionNode)):
        return node
    if (
        isinstance(node, (A.NamedType, A.PrimitiveType, A.IdentifierNode))
        and not getattr(node, "generic_args", None)
        and str(node.name) in bound
    ):
        return bound[str(node.name)]
    duplicate = copy.copy(node)
    for field, value in vars(node).items():
        if field not in _SKIPPED:
            setattr(duplicate, field, _concrete(value, bound))
    return duplicate
