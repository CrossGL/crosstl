"""Functions of a GLSL tessellation stage that use the stage's interface.

A GLSL function reads ``gl_TessCoord`` or ``gl_in`` and writes an output wherever it is declared. HLSL hands the same
values to the entry point as parameters, so :mod:`.hlsl_glsl_tessellation` rewrites them into the entry's variables:
the patch, the invocation, the structures the stage returns. It rewrites the functions that the entry calls the same
way, and :func:`pass_stage_values` gives each of them the variables it needs as parameters of the same names, which
every call passes on.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..semantics.declaration_scopes import ScopedRenamer
from ..semantics.hub_types import call_name
from ..semantics.stage_varyings import slots

__all__ = ["identifier_names", "pass_stage_values", "separate_shadowing_names"]


def identifier_names(*bodies):
    """The names of the variables that ``bodies`` use."""
    return {
        node.name
        for body in bodies
        for _p, _f, _k, node in slots(body)
        if isinstance(node, A.IdentifierNode)
    }


def separate_shadowing_names(functions, names, taken):
    """Rename the parameters and locals of ``functions`` that hide a stage variable of ``names``."""
    renamer = ScopedRenamer(taken, lambda node: node.name in names)
    for function in functions:
        if function.body is None:
            continue
        renames = {}
        for parameter in function.parameters or []:
            if parameter.name in names:
                renames[parameter.name] = renamer.fresh(parameter.name)
                parameter.name = renames[parameter.name]
        renamer.statements(function.body.statements or [], renames)


def _calls(function, helpers):
    """The calls of ``function`` to one of ``helpers``, which maps names to lists of functions."""
    return [
        node
        for _p, _f, _k, node in slots(function.body)
        if isinstance(node, A.FunctionCallNode) and call_name(node) in helpers
    ]


def pass_stage_values(entry, functions, values):
    """Pass the variables of ``entry`` that ``functions`` use to them.

    ``values`` are parameters that declare those variables. Functions of one name take the same ones, so that a call
    finds the same overload as before. The parameters go in front, where an argument with a default value can't precede
    them.
    """
    helpers = {}
    for function in functions:
        helpers.setdefault(function.name, []).append(function)
    known = {value.name for value in values}
    needed = {
        name: identifier_names(*(function.body for function in overloads)) & known
        for name, overloads in helpers.items()
    }
    calls = {
        name: [call for function in overloads for call in _calls(function, helpers)]
        for name, overloads in helpers.items()
    }
    changed = True
    while changed:
        changed = False
        for name, found in calls.items():
            passed = set().union(*(needed[call_name(call)] for call in found))
            if passed - needed[name]:
                needed[name] |= passed
                changed = True
    for call in _calls(entry, helpers) + [
        call for found in calls.values() for call in found
    ]:
        # ``args`` aliases ``arguments`` on call nodes.
        call.arguments = call.args = [
            A.IdentifierNode(value.name)
            for value in values
            if value.name in needed[call_name(call)]
        ] + list(call.arguments or [])
    for name, overloads in helpers.items():
        for function in overloads:
            function.parameters = [
                copy.deepcopy(value) for value in values if value.name in needed[name]
            ] + list(function.parameters or [])
