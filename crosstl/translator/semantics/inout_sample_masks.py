"""A fragment entry point's ``inout`` sample mask as an input, a local variable and an output.

HLSL lets a pixel shader take ``inout uint coverage : SV_Coverage``, which starts as the coverage of the pixel and
leaves as the mask it writes. GLSL, SPIR-V and Slang have two variables for it, the input ``gl_SampleMaskIn`` and the
output ``gl_SampleMask``. The entry point takes both. Its body works on a local variable that starts as the input, and
writes the output where it returns.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .rewrite import child_slots, get_child, set_child
from .storage_blocks import _walk

__all__ = ["entry_local_names", "separate_inout_sample_masks", "write_at_returns"]

_TARGETS = frozenset({"opengl", "vulkan", "slang"})
_NAMES = frozenset({"gl_samplemask", "sv_coverage"})


def _write_before_returns(statement, written):
    if isinstance(statement, A.BlockNode):
        statement.statements = [
            node
            for child in statement.statements
            for node in (
                (*copy.deepcopy(written), child)
                if isinstance(child, A.ReturnNode)
                else (child,)
            )
        ]
    for field, key in list(child_slots(statement)):
        child = get_child(statement, field, key)
        if isinstance(child, A.ReturnNode) and not isinstance(statement, A.BlockNode):
            child = A.BlockNode([*copy.deepcopy(written), child])
            set_child(statement, field, key, child)
        elif isinstance(child, A.ASTNode):
            _write_before_returns(child, written)


def write_at_returns(body, written) -> None:
    """Put the statements ``written`` wherever the entry point's ``body`` returns, its end included."""
    _write_before_returns(body, written)
    if not body.statements or not isinstance(body.statements[-1], A.ReturnNode):
        body.statements.extend(written)


def entry_local_names(function, name, *suffixes) -> list[str]:
    """``name`` with each of ``suffixes``, as names that the entry point ``function`` does not use."""
    taken = {p.name for p in function.parameters} | {
        getattr(node, "name", None) for node in _walk(function.body)
    }
    names = []
    for suffix in suffixes:
        made = f"{name}{suffix}"
        while made in taken:
            made += "_"
        names.append(made)
    return names


def _separate(function, index, parameter, attribute):
    local = parameter.name
    given_name, parameter.name = entry_local_names(function, local, "_in", "_out")
    given = A.ParameterNode(
        given_name,
        parameter.param_type,
        attributes=[A.AttributeNode("gl_SampleMaskIn", [])],
    )
    attribute.name = "gl_SampleMask"
    parameter.qualifiers = [
        "out" if str(q).lower() == "inout" else q for q in parameter.qualifiers
    ]
    function.parameters.insert(index, given)
    written = A.AssignmentNode(
        A.IdentifierNode(parameter.name), A.IdentifierNode(local), "="
    )
    write_at_returns(function.body, [A.ExpressionStatementNode(written)])
    declared = A.VariableNode(
        local, copy.deepcopy(parameter.param_type), A.IdentifierNode(given_name)
    )
    function.body.statements.insert(0, declared)


def separate_inout_sample_masks(program, target) -> None:
    """Split the ``inout`` sample masks of ``program``'s fragment entry points for a ``target`` with two variables."""
    if target not in _TARGETS:
        return
    for stage in (getattr(program, "stages", None) or {}).values():
        function = getattr(stage, "entry_point", None)
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        for index, parameter in enumerate(list(function.parameters or [])):
            if "inout" not in {str(q).lower() for q in parameter.qualifiers or []}:
                continue
            attribute = next(
                (
                    a
                    for a in parameter.attributes or []
                    if str(a.name).lower() in _NAMES
                ),
                None,
            )
            if attribute is not None:
                _separate(function, index, parameter, attribute)
