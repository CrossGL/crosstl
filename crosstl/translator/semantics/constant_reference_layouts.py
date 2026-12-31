"""Constant-buffer references with a declared layout, as constant buffers for targets that place their bytes.

An MSL stage entry binds a constant buffer as a reference parameter, ``constant Params& params [[buffer(2)]]``, and
the buffer holds one ``Params`` in the natural layout of MSL: a ``float3`` takes 16 bytes and a ``packed_float3``
12 at 4-byte alignment (MSL 3.2 section 2.2 and table 2.4). CrossGL keeps the parameter, and marks it
``@ buffer_layout(metal)`` where that layout differs from the ones the other targets give a reference parameter:
OpenGL and SPIR-V declare it as a std140 uniform block, which puts the ``float`` after a ``vec3`` at byte 12, and
HLSL as a ``ConstantBuffer<Params>``, which packs it the same way and moves a vector that would straddle a 16-byte
register.

The generators of those targets reproduce a declared layout for module-level constant buffers
(:mod:`..codegen.glsl_hlsl_cbuffer`, :mod:`..codegen.hlsl_glsl_block_registers`,
:mod:`..codegen.spirv_placed_blocks`). :func:`hoist_constant_reference_layouts` therefore moves each such parameter of
a stage entry into one: ``constant Params& params @buffer(2)`` becomes

    cbuffer params_block @buffer(2) @buffer_layout(metal) { Params params; }

with the parameter's attributes, and the parameter is removed. The block holds exactly one ``Params`` at byte 0, so
its bytes are the buffer's, and every ``params.member`` read in the entry and its callees reads the block member of
the same name. Two entries share one block when they declare the same parameter. Where the parameters share a name but
not a type or binding, the later entry's block and its references are renamed to ``<entry>_<name>``. HLSL and SPIR-V
output declare the other entries' resources at module level too, so there a block is renamed where one of those has its
name. A block of one compute entry is marked with it, so that generators let another entry use its slot. A marked
reference parameter of a function that is not a stage entry, and a marked parameter the function writes through, raise
:class:`ConstantReferenceLayoutError`.

Rust output reads a reference without a layout as std140 through the target's own structure, whose vectors of two and
three components are aligned to their component. One whose members that moves is marked ``std140`` and becomes a block.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.glsl_block_layout import declared_buffer_layout
from ..codegen.hlsl_entry_arguments import (
    ENTRY_ARGUMENT_ANNOTATION,
    GRAPHICS_ARGUMENT_ANNOTATION,
    GRAPHICS_ENTRIES_ANNOTATION,
    SHARED_ENTRY_ARGUMENT_ANNOTATION,
    rename_references,
)
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import iter_functions
from .structured_layouts import (
    RUST_TARGETS,
    StructuredLayoutUnsupportedError,
    layouts_agree,
)

__all__ = [
    "TARGETS",
    "ConstantReferenceLayoutError",
    "hoist_constant_reference_layouts",
    "is_constant_reference",
    "mark_constant_block_conflicts",
    "is_stage_entry",
    "stage_entry_ids",
]

HLSL_TARGETS = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
_ONE_NAMESPACE = HLSL_TARGETS | {"vulkan", "spirv"}
_BINDING_ATTRIBUTES = frozenset({"binding", "buffer", "sampler", "texture"})
TARGETS = HLSL_TARGETS | {
    "opengl",
    "glsl",
    "webgl",
    "vulkan",
    "spirv",
    "wgsl",
    "slang",
    "rust",
}


class ConstantReferenceLayoutError(TranslationDiagnostic):
    """A constant-buffer reference with a declared layout that the target cannot bind as a constant buffer."""

    code = f"{CODE_PREFIX}constant-reference-layout-unsupported"


def is_constant_reference(parameter):
    param_type = getattr(parameter, "param_type", None)
    return (
        isinstance(param_type, A.ReferenceType)
        and str(getattr(param_type, "address_space", "") or "").lower() == "constant"
    )


def is_stage_entry(function, entries):
    if id(function) in entries:
        return True
    return any(
        str(getattr(attribute, "name", "")).lower() == "stage_entry"
        for attribute in getattr(function, "attributes", None) or []
    )


def stage_entry_ids(program):
    stages = getattr(program, "stages", None) or {}
    values = stages.values() if isinstance(stages, dict) else stages
    return {
        id(stage.entry_point)
        for stage in values
        if getattr(stage, "entry_point", None) is not None
    }


def _compute_entries(program):
    stages = getattr(program, "stages", None) or {}
    return {
        id(stage.entry_point)
        for stage_type, stage in (stages.items() if isinstance(stages, dict) else ())
        if str(getattr(stage_type, "value", stage_type)).lower() == "compute"
        and getattr(stage, "entry_point", None) is not None
    }


def _attribute_key(attribute):
    arguments = tuple(
        str(getattr(argument, "name", None) or getattr(argument, "value", argument))
        for argument in getattr(attribute, "arguments", None) or []
    )
    return str(getattr(attribute, "name", "")), arguments


def _type_key(type_node):
    return str(type_node)


def _module_names(program):
    names = set()
    for collection in ("structs", "cbuffers", "global_variables", "constants"):
        for node in getattr(program, collection, None) or []:
            name = getattr(node, "name", None)
            if isinstance(name, str):
                names.add(name)
    names.update(
        function.name
        for function in iter_functions(program)
        if isinstance(getattr(function, "name", None), str)
    )
    return names


def _unused_name(base, taken):
    name, index = base, 1
    while name in taken:
        index += 1
        name = f"{base}{index}"
    taken.add(name)
    return name


def _mark_std140(program, parameter, function, entries, cache):
    """Mark a constant reference without a layout, which holds std140, where a Rust structure places it otherwise."""
    if not is_constant_reference(parameter) or not is_stage_entry(function, entries):
        return None
    element = parameter.param_type.referenced_type
    context = f"constant reference '{parameter.name}' of '{function.name}'"
    try:
        # std140 and std430 differ in arrays, matrices and nested structures, which the generator checks.
        if layouts_agree(program, element, "std430", "rust", context, cache):
            return None
    except StructuredLayoutUnsupportedError:
        return None
    parameter.attributes = [
        *(getattr(parameter, "attributes", None) or []),
        A.AttributeNode("buffer_layout", [A.IdentifierNode("std140")]),
    ]
    return "std140"


def _hoisted_parameters(program, target):
    """``[(function, parameter, layout)]`` for every marked constant reference, refusing the ones no block holds."""
    entries = stage_entry_ids(program)
    found, cache = [], {}
    for function in iter_functions(program):
        for parameter in getattr(function, "parameters", None) or []:
            layout = declared_buffer_layout(getattr(parameter, "attributes", None))
            if layout is None and target in RUST_TARGETS:
                layout = _mark_std140(program, parameter, function, entries, cache)
            if layout is None or not is_constant_reference(parameter):
                continue
            if not is_stage_entry(function, entries):
                raise ConstantReferenceLayoutError(
                    f"constant reference parameter '{parameter.name}' of '{function.name}' declares the {layout} "
                    "layout, but only a stage entry binds a constant buffer",
                    target=target,
                )
            if getattr(parameter.param_type, "is_mutable", False):
                raise ConstantReferenceLayoutError(
                    f"constant reference parameter '{parameter.name}' of '{function.name}' is mutable, but a "
                    "constant buffer is read-only",
                    target=target,
                )
            found.append((function, parameter, layout))
    return found


def _resources_left_in_place(program, hoisted):
    """The names of stage-entry resources that stay parameters."""
    entries = stage_entry_ids(program)
    moved = {id(parameter) for _function, parameter, _layout in hoisted}
    return {
        parameter.name
        for function in iter_functions(program)
        if is_stage_entry(function, entries)
        for parameter in getattr(function, "parameters", None) or []
        if id(parameter) not in moved
        and any(
            _attribute_key(attribute)[0].lower() in _BINDING_ATTRIBUTES
            for attribute in getattr(parameter, "attributes", None) or []
        )
    }


def _module_values(program):
    """The names of the module's variables and block members, which a new block cannot declare again."""
    values = list(getattr(program, "global_variables", None) or [])
    for block in getattr(program, "cbuffers", None) or []:
        values.extend(getattr(block, "members", None) or [])
    return {value.name for value in values}


_CONFLICT = "constant_block_name_conflict"


def _block_key(parameter):
    return (
        _type_key(parameter.param_type.referenced_type),
        tuple(_attribute_key(attribute) for attribute in parameter.attributes),
    )


def mark_constant_block_conflicts(stages, dropped):
    """Keep the same block names when the first declaration belongs to an unselected kernel.

    Only inspect explicitly laid out parameter declarations. An unselected body or an invalid layout
    in it must not prevent the selected kernels from translating.
    """
    first = {}
    for stage in stages:
        function = stage.entry_point
        for parameter in getattr(function, "parameters", None) or []:
            if (
                not is_constant_reference(parameter)
                or declared_buffer_layout(parameter.attributes) is None
            ):
                continue
            key = _block_key(parameter)
            if (
                first.setdefault(parameter.name, key) != key
                and id(function) not in dropped
            ):
                parameter.add_annotation(_CONFLICT, True)


def hoist_constant_reference_layouts(program, target) -> int:
    """Move marked constant-reference parameters of stage entries into module constant buffers; returns how many
    blocks were declared."""
    target = str(target or "")
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    hoisted = _hoisted_parameters(program, target)
    if not hoisted:
        return 0
    cbuffers = getattr(program, "cbuffers", None)
    if not isinstance(cbuffers, list):
        raise ConstantReferenceLayoutError(
            "the program has no constant-buffer list to receive the constant references",
            target=target,
        )
    taken = _module_names(program)
    compute = _compute_entries(program)
    declared = (
        _resources_left_in_place(program, hoisted)
        if target in _ONE_NAMESPACE
        else set()
    ) | _module_values(program)
    blocks = {}
    for function, parameter, _layout in hoisted:
        referenced = parameter.param_type.referenced_type
        name = parameter.name
        key = _block_key(parameter)
        if (
            parameter.get_annotation(_CONFLICT)
            or name in declared
            or (name in blocks and blocks[name][0] != key)
        ):
            name = _unused_name(f"{function.name}_{name}", taken)
            rename_references(function, {parameter.name: name})
        if name in blocks:
            blocks[name][2].append(function)
        else:
            block = A.StructNode(
                _unused_name(f"{name}_block", taken),
                [A.StructMemberNode(name, referenced)],
                attributes=list(parameter.attributes),
            )
            block.is_cbuffer = True
            blocks[name] = (key, block, [function])
            cbuffers.append(block)
        function.parameters = [
            other for other in function.parameters if other is not parameter
        ]
    for _key, block, functions in blocks.values():
        if any(id(function) not in compute for function in functions):
            if not any(id(function) in compute for function in functions):
                block.add_annotation(GRAPHICS_ARGUMENT_ANNOTATION, True)
                block.add_annotation(
                    GRAPHICS_ENTRIES_ANNOTATION,
                    tuple(function.name for function in functions),
                )
        elif len(functions) == 1:
            block.add_annotation(ENTRY_ARGUMENT_ANNOTATION, functions[0].name)
        else:
            block.add_annotation(
                SHARED_ENTRY_ARGUMENT_ANNOTATION,
                tuple(function.name for function in functions),
            )
    return len(blocks)
