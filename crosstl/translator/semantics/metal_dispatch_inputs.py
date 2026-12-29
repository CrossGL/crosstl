"""Metal's kernel inputs that describe the dispatch, written with CrossGL's built-in variables.

MSL gives a kernel more inputs than CrossGL has names for (MSL 3.2 section 5.2.3.6), and the importer keeps the
attribute of such a parameter. Output for a target without the attribute then held an ordinary parameter, which was
an entry point input of no stage in WGSL, and in SPIR-V, Slang, HLSL, CUDA, HIP and Mojo a value that nothing sets.
:func:`lower_metal_dispatch_inputs` writes each one with the built-in variables it equals:

- ``dispatch_threads_per_threadgroup`` is ``gl_WorkGroupSize``, ``dispatch_simdgroups_per_threadgroup`` is
  ``gl_NumSubgroups`` and ``thread_execution_width`` is ``gl_SubgroupSize``;
- ``threads_per_grid`` is ``gl_NumWorkGroups * gl_WorkGroupSize``, because the other targets dispatch whole groups;
- ``quadgroups_per_threadgroup`` is the size of the group in quads of four threads.

``grid_origin`` and ``grid_size`` describe the region of a stage-in dispatch, which no other target has, and the
threadgroup memory of a fragment function is the memory of a tile. Both are refused, and so are a thread's quad and
its number in it for CUDA and HIP, whose output made them kernel arguments.

Mesh and object functions take ``threads_per_threadgroup``, ``threadgroups_per_grid`` and ``threads_per_grid`` too. HLSL
and Slang have no inputs for them in these stages, so they become reads of the built-in variables, which
:mod:`.glsl_mesh_stages` writes for each target.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .builtin_input_reads import stage_entries
from .hub_types import type_from_node
from .rewrite import call

__all__ = ["MetalDispatchInputUnsupportedError", "lower_metal_dispatch_inputs"]

_CARRYING = frozenset({"metal", "cgl", "crossgl", ""})
_DIRECT = frozenset({"opengl", "glsl", "webgl", "gles", "essl"})
_HLSL = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
_SLANG = frozenset({"slang"})
_MESH_STAGES = frozenset({"mesh", "task", "amplification", "object"})
_MESH_SIZES = frozenset({"gl_WorkGroupSize", "gl_NumWorkGroups"})
_RENAMED = {
    "dispatch_threads_per_threadgroup": "gl_WorkGroupSize",
    "dispatch_simdgroups_per_threadgroup": "gl_NumSubgroups",
    "thread_execution_width": "gl_SubgroupSize",
}
_COMPUTED = frozenset(
    {
        "threads_per_grid",
        "quadgroups_per_threadgroup",
        "dispatch_quadgroups_per_threadgroup",
    }
)
_REFUSED = {
    "grid_origin": "the origin of a stage-in region",
    "grid_size": "the size of a stage-in region",
}
# The generators of the other targets compute or refuse these.
_REFUSED_AS_ARGUMENTS = {
    "gl_QuadGroupID": "the number of a thread's quad",
    "gl_QuadGroupInvocationID": "the number of a thread in its quad",
}
_KERNEL_ARGUMENT_TARGETS = frozenset({"cuda", "hip"})


class MetalDispatchInputUnsupportedError(TranslationDiagnostic):
    """A Metal kernel input, or tile memory, that a target has no value for."""

    code = f"{CODE_PREFIX}metal-dispatch-input-unsupported"


def _uint(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _threads_per_grid(lanes):
    groups, size = (
        A.IdentifierNode(name) for name in ("gl_NumWorkGroups", "gl_WorkGroupSize")
    )
    threads = A.BinaryOpNode(groups, "*", size)
    return threads if lanes == 3 else A.MemberAccessNode(threads, "xyz"[:lanes])


def _quads_per_threadgroup():
    sizes = [
        A.MemberAccessNode(A.IdentifierNode("gl_WorkGroupSize"), component)
        for component in "xyz"
    ]
    threads = A.BinaryOpNode(A.BinaryOpNode(sizes[0], "*", sizes[1]), "*", sizes[2])
    return A.BinaryOpNode(A.BinaryOpNode(threads, "+", _uint(3)), "/", _uint(4))


def _constructor(value):
    """The CrossGL constructor of an integer type ``value``, or ``None`` for ``uint`` and its vectors."""
    if value.kind == "u" and value.bits == 32:
        return None
    if value.lanes == 1:
        width = "" if value.bits == 32 else str(value.bits)
        return f"{'u' if value.kind == 'u' else ''}int{width}"
    width = "" if value.bits == 32 else str(value.bits)
    return f"{value.kind}{width}vec{value.lanes}"


def _computed(name, declared):
    value = type_from_node(declared)
    if value is None or value.kind not in "iu":
        return None
    if name == "threads_per_grid":
        result = _threads_per_grid(value.lanes)
    else:
        result = _quads_per_threadgroup()
    constructor = _constructor(value)
    return result if constructor is None else call(constructor, [result])


def _lower_mesh_stage(entry, target):
    """Read the sizes of the dispatch in a mesh or task stage from CrossGL's built-in variables."""
    body = getattr(getattr(entry, "body", None), "statements", None)
    if not isinstance(body, list):
        return
    kept, prologue = [], []
    for parameter in entry.parameters or []:
        value = type_from_node(parameter.param_type)
        read = None
        for _attribute, name in _names(parameter):
            if name in _MESH_SIZES and target in _HLSL | _SLANG:
                read = A.IdentifierNode(name)
                if value is not None and value.lanes < 3:
                    read = A.MemberAccessNode(read, "xyz"[: value.lanes])
            elif name == "threads_per_grid" and value is not None:
                read = _threads_per_grid(value.lanes)
        constructor = None if read is None or value is None else _constructor(value)
        if read is None:
            kept.append(parameter)
        else:
            read = read if constructor is None else call(constructor, [read])
            prologue.append(A.VariableNode(parameter.name, parameter.param_type, read))
    if prologue:
        entry.parameters = kept
        body[:0] = prologue


def _names(parameter):
    for attribute in getattr(parameter, "attributes", None) or []:
        yield attribute, str(getattr(attribute, "name", "") or "")


def _is_threadgroup_memory(parameter):
    declared = getattr(parameter, "param_type", None)
    space = str(getattr(declared, "address_space", "") or "").lower()
    qualifiers = {str(q).lower() for q in getattr(parameter, "qualifiers", None) or []}
    return bool({"threadgroup", "groupshared", "workgroup"} & {space, *qualifiers})


def _refuse(target, detail, hint=""):
    raise MetalDispatchInputUnsupportedError(
        f"{detail}, which {target} has no form of" + (f". {hint}" if hint else ""),
        target=target,
    )


def _lower_kernel(entry, target):
    body = getattr(getattr(entry, "body", None), "statements", None)
    if not isinstance(body, list):
        return
    refused = _REFUSED
    if target in _KERNEL_ARGUMENT_TARGETS:
        refused = {**_REFUSED, **_REFUSED_AS_ARGUMENTS}
    kept, prologue = [], []
    for parameter in entry.parameters or []:
        value = None
        for attribute, name in _names(parameter):
            if name in _RENAMED:
                attribute.name = _RENAMED[name]
            elif name in refused:
                _refuse(
                    target,
                    f"kernel '{entry.name}' takes {refused[name]} in '{parameter.name}'",
                )
            elif name in _COMPUTED and not (
                name == "threads_per_grid" and target in _DIRECT | _HLSL
            ):
                value = _computed(name, parameter.param_type)
        if value is None:
            kept.append(parameter)
        else:
            prologue.append(A.VariableNode(parameter.name, parameter.param_type, value))
    if prologue:
        entry.parameters = kept
        body[:0] = prologue


def lower_metal_dispatch_inputs(program, source, target) -> None:
    """Write the dispatch inputs of ``program``'s Metal kernels for ``target``, or refuse those it has no value for."""
    target = str(target or "").lower()
    if (
        str(source or "").lower() not in {"metal", "cgl", "crossgl"}
        or target in _CARRYING
        or not isinstance(program, A.ShaderNode)
    ):
        return
    for kind, entry, _helpers, _stage in stage_entries(program):
        if entry is None:
            continue
        if kind == "compute":
            _lower_kernel(entry, target)
        elif kind in _MESH_STAGES:
            _lower_mesh_stage(entry, target)
        elif kind == "fragment":
            for parameter in entry.parameters or []:
                if _is_threadgroup_memory(parameter):
                    _refuse(
                        target,
                        f"fragment function '{entry.name}' takes '{parameter.name}' in the threadgroup memory of "
                        "its tile",
                        hint="Move the tile data into a buffer written by an earlier pass, or keep this stage on Metal.",
                    )
