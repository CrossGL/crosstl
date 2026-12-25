"""Dependent ``static_assert`` declarations of generics: checked in specializations, never in the template.

A static assertion declared in a generic structure whose condition names one of the structure's parameters, directly
or through the initializers of the structure's own static members, is a dependent assertion. C++ checks it when the template is instantiated, once for each specialization; a template that is
never instantiated is not checked at all (C++17 [temp.res]/8, MSL 4.1 section 1.4). The parser records the template
and its parameters on every assertion declared in a generic structure's body (``StaticAssertNode.template`` and
``StaticAssertNode.generic_params``). An importer materializes each specialization the program names as a structure of
its own, with the substituted condition, and keeps the template beside them; the Metal, HLSL and GLSL generators emit
a generic structure only as the instantiations the program names.

:func:`resolve_template_assertions` removes the dependent assertions of a generic structure that no live code names,
the same templates :mod:`.declared_types` leaves unread: none of them is ever instantiated. A dependent assertion of a
template that live code still names would have to be checked once per instantiation, which the translator does not
do, so it raises :class:`~.static_assertions.StaticAssertionUnresolvedError`. A structure-scope assertion that names
none of its template's parameters stays, and :mod:`.static_assertions` checks it like any other.

The dependent assertions in the body of a generic function that no entry point reaches go the same way: an importer
that wrote its instantiations as functions of their own keeps the template too. Those of a function that is reached
stay, for :mod:`.static_assertions` to refuse.
"""

from __future__ import annotations

import re

from .. import ast as A
from .declared_types import _dead_functions, _nodes, _uninstantiated_templates
from .static_assertions import StaticAssertionUnresolvedError, _condition_text

__all__ = ["resolve_template_assertions"]

_NAME = re.compile(r"[A-Za-z_]\w*")
# An importer spells a source expression it does not model as one identifier, each character no identifier may hold
# written as ``_u`` and its code point in hex (``metal::is_same_v<T, U>`` becomes ``metal_u3a_u3ais_same_v_u3cT...``).
# Every ASCII punctuation character has two hex digits.
_ESCAPED_CHARACTER = re.compile(r"_u[0-9a-f]{2}")


def _condition_names(condition):
    """Every identifier spelled in ``condition``: value names, callees, names in type and escaped source spellings."""
    names = set()
    for node in _nodes(condition):
        if isinstance(node, A.LiteralNode):
            continue
        for field, value in vars(node).items():
            if field in ("parent", "source_location", "op") or not isinstance(
                value, str
            ):
                continue
            for name in _NAME.findall(value):
                names.add(name)
                names.update(part for part in _ESCAPED_CHARACTER.split(name) if part)
    return names


def _member_constant_names(program):
    """For each generic structure, the names that the initializer of each of its members spells."""
    constants = {}
    for struct in getattr(program, "structs", None) or []:
        if not isinstance(struct, A.StructNode) or not struct.generic_params:
            continue
        constants[struct.name] = {
            member.name: _condition_names(member.default_value)
            for member in struct.members
            if getattr(member, "default_value", None) is not None
        }
    return constants


def _is_dependent(assertion, member_constants):
    parameters = set(getattr(assertion, "generic_params", None) or ())
    template = getattr(assertion, "template", None)
    if not template or not parameters:
        return False
    constants = member_constants.get(template, {})
    pending = _condition_names(assertion.condition)
    seen = set()
    while pending:
        if pending & parameters:
            return True
        seen |= pending
        pending = {
            name for member in pending for name in constants.get(member, ())
        } - seen
    return False


def _instantiated_template_names(program, skip):
    """The names of the generic structures that live code names, directly or through another named template."""
    unread = _uninstantiated_templates(program, skip)
    return {
        node.name
        for node in _nodes(program, skip)
        if isinstance(node, A.StructNode)
        and getattr(node, "generic_params", None)
        and isinstance(node.name, str)
        and id(node) not in unread
    }


def _drop_unreached_function_assertions(program):
    """Remove the dependent assertions in the bodies of generic functions no entry reaches; returns how many."""
    generic = [
        node
        for node in _nodes(program)
        if isinstance(node, A.FunctionNode) and node.generic_params
    ]
    bodies = []
    for function in generic:
        parameters = {parameter.name for parameter in function.generic_params}
        for node in _nodes(function):
            for value in vars(node).values():
                if isinstance(value, list) and any(
                    isinstance(item, A.StaticAssertNode) for item in value
                ):
                    bodies.append((function, parameters, value))
    if not bodies:
        return 0
    dead = _dead_functions(program)
    removed = 0
    for function, parameters, statements in bodies:
        if id(function) not in dead:
            continue
        kept = [
            item
            for item in statements
            if not isinstance(item, A.StaticAssertNode)
            or not _condition_names(item.condition) & parameters
        ]
        removed += len(statements) - len(kept)
        statements[:] = kept
    return removed


def resolve_template_assertions(program, target) -> int:
    """Remove the dependent assertions of generics no live code names; returns how many.

    Raises :class:`~.static_assertions.StaticAssertionUnresolvedError` for the first dependent assertion of a generic
    structure that live code still names.
    """
    if not isinstance(program, A.ShaderNode):
        return 0
    in_functions = _drop_unreached_function_assertions(program)
    declared = list(getattr(program, "static_assertions", None) or [])
    if not any(getattr(assertion, "template", None) for assertion in declared):
        return in_functions
    constants = _member_constant_names(program)
    dependent = [
        assertion for assertion in declared if _is_dependent(assertion, constants)
    ]
    if not dependent:
        return in_functions
    # The dependent assertions are not code that instantiates anything: a template named only by them is unused.
    skip = _dead_functions(program) | {id(assertion) for assertion in dependent}
    instantiated = _instantiated_template_names(program, skip)
    for assertion in dependent:
        if assertion.template in instantiated:
            parameters = ", ".join(assertion.generic_params)
            raise StaticAssertionUnresolvedError(
                str(target or ""),
                _condition_text(assertion.condition),
                f"it depends on the type parameters ({parameters}) of the generic structure "
                f"{assertion.template}, which live code instantiates, and the translator does not check an "
                "assertion once for each instantiation",
            )
    removed = {id(assertion) for assertion in dependent}
    program.static_assertions = [
        assertion for assertion in declared if id(assertion) not in removed
    ]
    return in_functions + len(removed)
