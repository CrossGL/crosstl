"""Calls that find an overload of a program's own function by converting an argument.

GLSL 4.60 section 6.1 converts the arguments of a call when no overload has their exact types: with ``float over(float)``
and ``float over(vec2)``, ``over(ivec2(1, 2))`` calls the second one. Other languages choose by other rules, and some
convert between any two scalar types, so :func:`convert_overloaded_arguments` writes the conversion out:
``over(vec2(ivec2(1, 2)))``.
"""

from __future__ import annotations

from crosstl.translator.semantics.bit_reinterpretations import glsl_bit_reinterpretation

from .aggregate_equality import GlslExpressionTypes
from .explicit_operand_types import number_type

__all__ = ["convert_overloaded_arguments", "overloaded_signatures"]

_WRITTEN = frozenset({"out", "inout"})


def overloaded_signatures(functions):
    """The parameters of each function with overloads of one length: ``{(name, length): {((type, written), ...)}}``."""
    signatures = {}
    for function in functions or []:
        name = getattr(function, "name", None)
        parameters = getattr(function, "params", None) or []
        if name:
            signature = tuple(map(_parameter, parameters))
            signatures.setdefault((name, len(parameters)), set()).add(signature)
    return {key: found for key, found in signatures.items() if len(found) > 1}


def _parameter(parameter):
    if isinstance(parameter, tuple):
        return str(parameter[0]).split()[-1], False
    words = str(getattr(parameter, "vtype", "") or "").split()
    qualifiers = {str(q).lower() for q in getattr(parameter, "qualifiers", None) or []}
    if getattr(parameter, "array_sizes", None) or getattr(parameter, "is_array", False):
        words.append("[]")
    return words[-1] if words else "", bool(_WRITTEN & (qualifiers | set(words)))


def convert_overloaded_arguments(importer, name, arguments, rendered):
    """``rendered``, the text of ``arguments``, with the conversions that choose an overload of ``name`` written out."""
    overloads = importer.overloaded_functions.get((name, len(arguments)))
    if not overloads:
        return rendered
    types = GlslExpressionTypes(importer)
    given = [types.type_of(argument) for argument in arguments]
    if None in given or any(
        all(found == declared for found, (declared, _written) in zip(given, overload))
        for overload in overloads
    ):
        return rendered
    # A built-in can be a better match than every user overload. A cast to
    # a wider argument here would hide the exact signature from lowering.
    if len(given) == 1 and glsl_bit_reinterpretation(name, given[0]) is not None:
        return rendered
    ranked = [
        (ranks, overload)
        for overload in overloads
        if None not in (ranks := [_rank(*pair) for pair in zip(given, overload)])
    ]
    best = [
        overload
        for ranks, overload in ranked
        if all(
            all(mine <= theirs for mine, theirs in zip(ranks, other))
            for other, _overload in ranked
        )
    ]
    if len(best) != 1:
        return rendered
    return [
        text if found == declared else f"{importer.convert_type(declared)}({text})"
        for text, found, (declared, _written) in zip(rendered, given, best[0])
    ]


def _rank(found, parameter):
    """How far the conversion of ``found`` to the type of ``parameter`` is, or ``None`` where GLSL has none."""
    declared, written = parameter
    if found == declared:
        return 0
    source, target = number_type(found), number_type(declared)
    if written or source is None or target is None or source.width != target.width:
        return None
    if source.kind == "f":
        widens = target.kind == "f" and target.bits > source.bits
        return 1 if widens else None
    if target.kind == "f":
        # An integer becomes a float rather than a double.
        return 2 if target.bits <= 32 else 3
    if (source.bits, source.kind == "u") >= (target.bits, target.kind == "u"):
        return None
    return 2
