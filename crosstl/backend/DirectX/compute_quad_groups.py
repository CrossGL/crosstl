"""The quads of an HLSL compute, mesh or amplification entry point, written as a CrossGL derivative group.

HLSL forms the quads of these stages from the thread group size (Shader Model 6.6, "Derivatives and quad
operations in compute"): 2x2 blocks of the x and y thread ids when both dimensions are even, and otherwise four
consecutive values of ``SV_GroupIndex``, which needs the thread count to be a multiple of four. The size is not
enough in CrossGL, whose quads are four consecutive lanes unless the stage declares
``layout(derivative_group_quadsKHR) in;`` or ``layout(derivative_group_linearKHR) in;``. The importer therefore
writes the group HLSL's rule picks, on the stages whose quads can be observed: the ones that call a quad operation,
a derivative, or a texture method that takes implicit derivatives, directly or through a function.

A thread group that fits neither rule has undefined quads in HLSL, so no group is written for it, nor for a size
that is not a constant the importer can evaluate.
"""

from __future__ import annotations

import re

from ..common_ast import (
    FunctionCallNode,
    MemberAccessNode,
    MethodCallNode,
    TextureSampleNode,
)
from .struct_methods import walk

QUAD_STAGES = frozenset({"compute", "mesh", "task"})
QUADS_LAYOUT = "layout(derivative_group_quadsKHR) in;"
LINEAR_LAYOUT = "layout(derivative_group_linearKHR) in;"

_QUAD_FUNCTIONS = frozenset(
    {
        "QuadAll",
        "QuadAny",
        "QuadReadAcrossDiagonal",
        "QuadReadAcrossX",
        "QuadReadAcrossY",
        "QuadReadLaneAt",
        "ddx",
        "ddx_coarse",
        "ddx_fine",
        "ddy",
        "ddy_coarse",
        "ddy_fine",
        "fwidth",
    }
)
_IMPLICIT_DERIVATIVE_METHODS = frozenset(
    {
        "CalculateLevelOfDetail",
        "CalculateLevelOfDetailUnclamped",
        "Sample",
        "SampleBias",
        "SampleCmp",
        "SampleCmpBias",
        "WriteSamplerFeedback",
        "WriteSamplerFeedbackBias",
    }
)


def _called_name(node):
    """``(name, is_method)`` of a call, or ``(None, False)`` for any other node."""
    if isinstance(node, MethodCallNode):
        return str(node.method), True
    if isinstance(node, FunctionCallNode):
        if isinstance(node.name, MemberAccessNode):
            return str(node.name.member), True
        return str(getattr(node.name, "name", node.name)), False
    if isinstance(node, TextureSampleNode):
        return ("Sample" if node.lod is None else "SampleLevel"), True
    return None, False


def _reads_quads(entry, functions, struct_methods, children):
    """Whether ``entry`` or a function or method it reaches calls an operation that reads its quad."""
    functions_by_name = {}
    for function in functions:
        if not getattr(function, "is_prototype", False):
            functions_by_name.setdefault(function.name, []).append(function)
    methods_by_name = {}
    for methods in struct_methods.values():
        for name, method in methods.items():
            if method.definition is not None:
                methods_by_name.setdefault(name, []).append(method.definition)

    pending = [entry]
    seen = {id(entry)}
    while pending:
        for node in walk(getattr(pending.pop(), "body", None), children):
            name, is_method = _called_name(node)
            if name is None:
                continue
            callees = functions_by_name.get(name, []) + methods_by_name.get(name, [])
            if is_method:
                callees = methods_by_name.get(name, [])
            if not callees and name in (
                _IMPLICIT_DERIVATIVE_METHODS if is_method else _QUAD_FUNCTIONS
            ):
                return True
            for callee in callees:
                if id(callee) not in seen:
                    seen.add(id(callee))
                    pending.append(callee)
    return False


def thread_group_size_arguments(codegen, arguments):
    """The ``[numthreads]`` arguments as CrossGL text, with constant expressions replaced by their values.

    An argument that reads a specialization constant keeps its expression.
    """
    rendered = []
    for argument in arguments:
        text = str(codegen.generate_expression(argument))
        value = None
        if codegen.specialization_constant_names.isdisjoint(
            re.findall(r"[A-Za-z_]\w*", text)
        ):
            value = codegen.parse_template_dimension(text)
        rendered.append(text if value is None else str(value))
    return rendered


def _thread_group_size(codegen, entry):
    """The constant ``[numthreads(x, y, z)]`` of ``entry``, or None."""
    for attribute in getattr(entry, "attributes", None) or []:
        if str(getattr(attribute, "name", "")).lower() == "numthreads":
            size = thread_group_size_arguments(codegen, attribute.args)
            if len(size) == 3 and all(
                re.fullmatch(r"[1-9]\d*", value) for value in size
            ):
                return [int(value) for value in size]
    return None


def compute_quad_group_layout(codegen, stage_name, entry, functions):
    """The ``layout(derivative_group_*) in;`` line that states the quads of ``entry``, or an empty string."""
    if stage_name not in QUAD_STAGES:
        return ""
    size = _thread_group_size(codegen, entry)
    if size is None:
        return ""
    x, y, z = size
    if x % 2 == 0 and y % 2 == 0:
        layout = QUADS_LAYOUT
    elif (x * y * z) % 4 == 0:
        layout = LINEAR_LAYOUT
    else:
        return ""
    if not _reads_quads(
        entry, functions, codegen.struct_methods, codegen.iter_ast_children
    ):
        return ""
    return f"        {layout}\n"
