"""Constant-buffer references as buffers of one element, for targets that receive a pointer or limit constant buffers.

An MSL kernel's ``constant Light& light [[buffer(1)]]`` is the address of one ``Light`` that the host wrote in MSL's
layout, where a ``float3`` takes 16 bytes (MSL 3.2 section 2.2). CrossGL marks the parameter
``@ buffer_layout(metal)`` where other targets place a member at another byte. CUDA and HIP output declared
``const Light& light``, which the device receives as the same address, over a structure whose ``float3`` takes 12
bytes: the ``float`` after it was read 4 bytes too early.

Buffers with a declared layout already keep it there (:mod:`.structured_layouts` reads them as 32-bit words).
:func:`declare_constant_references_as_buffers` therefore turns each such parameter into ``StructuredBuffer<Light>`` with
the same attributes, and each use of ``light`` into ``buffer_load(light, 0)``. The host binds the same address. A
reference whose members the target's own structure puts at the same bytes stays as it is.

The importer marks a reference that every other target lays out as MSL does ``@ host_layout(metal)``: for CUDA and HIP
it reads like ``@ buffer_layout(metal)``, and for the others the mark is dropped.

A Direct3D constant buffer holds 65,536 bytes (:mod:`.constant_buffer_size`). HLSL output reads a larger reference of an
entry point from such a buffer too, so the host binds it as a shader resource view.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.glsl_block_layout import declared_buffer_layout
from ..codegen.hlsl_entry_arguments import rename_references
from .constant_buffer_size import CONSTANT_BUFFER_LIMIT
from .constant_reference_layouts import (
    ConstantReferenceLayoutError,
    is_constant_reference,
)
from .hub_types import iter_functions
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import program_stages
from .structured_layouts import (
    CUDA_TARGETS,
    HLSL_TARGETS,
    StructuredLayoutUnsupportedError,
    element_stride,
    layouts_agree,
)

__all__ = [
    "declare_constant_references_as_buffers",
    "declare_reference_arrays_as_buffers",
]

_PLACEHOLDER = "crossgl constant reference"
_HOST_LAYOUT = "host_layout"
_SOURCE_RULES = {"metal": "metal", "std430": "std430", "hlsl_structured": "hlsl"}


def _nodes(node):
    yield node
    for field, key in child_slot_list(node):
        yield from _nodes(get_child(node, field, key))


def _load_elements(node, name):
    """Make each use of the placeholder below ``node`` the only element of the buffer ``name``."""
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        if isinstance(child, A.IdentifierNode) and child.name == _PLACEHOLDER:
            index = A.LiteralNode(0, A.PrimitiveType("int"))
            element = call("buffer_load", [A.IdentifierNode(name), index])
            set_child(node, field, key, element)
        else:
            _load_elements(child, name)


def _unshadowed(name, function):
    """``name``, or a longer one where a local variable of ``function`` hides it, which buffer reads cannot follow."""
    taken = {
        node.name for node in _nodes(function.body) if isinstance(node, A.VariableNode)
    }
    taken |= {other.name for other in function.parameters if other.name != name}
    if name not in taken:
        return name
    index, fresh = 1, f"{name}_buffer"
    while fresh in taken:
        index += 1
        fresh = f"{name}_buffer{index}"
    return fresh


def _settle_host_layout(parameter, reads):
    """Make the mark of ``parameter`` a declared layout where the target ``reads`` it, and remove it elsewhere."""
    attributes = getattr(parameter, "attributes", None) or []
    marks = [item for item in attributes if str(item.name).lower() == _HOST_LAYOUT]
    if not marks:
        return
    kept = [item for item in attributes if item not in marks]
    if reads:
        kept.append(A.AttributeNode("buffer_layout", list(marks[0].arguments)))
    parameter.attributes = kept


def _declare_as_buffer(function, parameter, element):
    """Make the reference ``parameter`` a buffer of ``element``, and each use of it the buffer's only element."""
    rename_references(function, {parameter.name: _PLACEHOLDER})
    parameter.name = _unshadowed(parameter.name, function)
    _load_elements(function.body, parameter.name)
    parameter.param_type = A.NamedType("StructuredBuffer", [element])


def _exceeds_constant_buffer(program, parameter, function, cache):
    """Whether the host writes more bytes for a constant reference than a Direct3D constant buffer holds."""
    if not is_constant_reference(parameter):
        return False
    attributes = getattr(parameter, "attributes", None) or []
    layout = declared_buffer_layout(attributes)
    if any(str(item.name).lower() == _HOST_LAYOUT for item in attributes):
        layout = "metal"
    element = parameter.param_type.referenced_type
    context = f"constant reference '{parameter.name}' of '{function.name}'"
    try:
        rules = _SOURCE_RULES.get(layout, "std430")
        stride = element_stride(program, element, rules, context, cache)
    except StructuredLayoutUnsupportedError:
        return False
    return stride > CONSTANT_BUFFER_LIMIT


def _declare_large_references(program) -> int:
    """Turn the constant references of entry points that no constant buffer holds into buffers."""
    cache, changed = {}, 0
    for stage in program_stages(program):
        function = stage.entry_point
        for parameter in getattr(function, "parameters", None) or []:
            if not _exceeds_constant_buffer(program, parameter, function, cache):
                continue
            _settle_host_layout(parameter, True)
            if declared_buffer_layout(parameter.attributes) is None:
                mark = A.AttributeNode("buffer_layout", [A.IdentifierNode("std430")])
                parameter.attributes = [*(parameter.attributes or []), mark]
            _declare_as_buffer(
                function, parameter, parameter.param_type.referenced_type
            )
            changed += 1
    return changed


def declare_reference_arrays_as_buffers(program, target) -> int:
    """Turn the marked references to constant arrays, ``constant Light (&lights)[4]``, of entry points into buffers.

    HLSL output declares them as buffers in any case, and gives the elements of a declared one their layout.
    """
    changed = 0
    if str(target or "") not in HLSL_TARGETS or not isinstance(program, A.ShaderNode):
        return changed
    for stage in program_stages(program):
        for parameter in getattr(stage.entry_point, "parameters", None) or []:
            declared = parameter.param_type
            qualifiers = getattr(parameter, "qualifiers", None) or []
            if (
                isinstance(declared, A.ArrayType)
                and declared.size is not None
                and not isinstance(declared.element_type, A.ArrayType)
                and "constant" in qualifiers
                and declared_buffer_layout(parameter.attributes) is not None
            ):
                parameter.param_type = A.NamedType(
                    "StructuredBuffer", [declared.element_type]
                )
                parameter.qualifiers = [q for q in qualifiers if q != "constant"]
                changed += 1
    return changed


def declare_constant_references_as_buffers(program, target) -> int:
    """Turn the marked constant references that ``target`` lays out differently into buffers; returns how many."""
    if not isinstance(program, A.ShaderNode):
        return 0
    reads = str(target or "") in CUDA_TARGETS
    cache, changed = {}, 0
    if str(target or "") in HLSL_TARGETS:
        changed = _declare_large_references(program)
    for function in iter_functions(program):
        for parameter in getattr(function, "parameters", None) or []:
            _settle_host_layout(parameter, reads)
            if not reads:
                continue
            layout = declared_buffer_layout(getattr(parameter, "attributes", None))
            if layout is None or not is_constant_reference(parameter):
                continue
            element = parameter.param_type.referenced_type
            context = f"constant reference '{parameter.name}' of '{function.name}'"
            try:
                if layouts_agree(
                    program, element, _SOURCE_RULES[layout], "cuda", context, cache
                ):
                    continue
            except (KeyError, StructuredLayoutUnsupportedError) as error:
                raise ConstantReferenceLayoutError(
                    f"{context}: its {layout} layout has no form in {target} output ({error})",
                    target=target,
                ) from error
            _declare_as_buffer(function, parameter, element)
            changed += 1
    return changed
