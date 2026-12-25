"""Threadgroup memory whose size the host sets, on targets that fix it in the shader.

A Metal kernel takes threadgroup memory as an argument, ``threadgroup float* scratch [[threadgroup(0)]]``, and the host
gives its size in bytes with ``setThreadgroupMemoryLength:atIndex:``. Vulkan, WebGPU, Slang and Direct3D declare
workgroup memory in the shader. A specialization constant may size it there, so the host still chooses:

.. code-block:: c

    @ constant_id(0) const int sort_scratch_bytes = 16384;
    void sort() { threadgroup float scratch[sort_scratch_bytes / 4]; ... }

The constant is named after the kernel and the argument, and counts bytes as Metal does. By default the arguments of a
kernel share the 16,384 bytes that every Vulkan and WebGPU device has. HLSL has no specialization constants: its output
declares each one as a ``static const``, whose value the host replaces when it compiles a variant.
"""

from __future__ import annotations

from itertools import count

from .. import ast as A
from ..codegen.host_workgroup_size_ids import (
    host_workgroup_size_ids,
    program_specialization_ids,
)
from ..codegen.stage_utils import function_stage_name
from .compute_entry_values import _global_names, _unique
from .hub_types import iter_functions, type_from_node
from .memory_views import ViewWords, _ViewError, layout_rules

__all__ = ["TARGETS", "declare_host_threadgroup_memory"]

TARGETS = frozenset({"directx", "hlsl", "slang", "vulkan", "spirv", "wgsl"})
_WORKGROUP = frozenset({"threadgroup", "workgroup", "groupshared", "shared"})
_DEVICE_BYTES = 16384


def _threadgroup_type(parameter):
    """The type a threadgroup pointer or reference ``parameter`` designates, and whether it is a pointer."""
    declared = parameter.param_type
    spaces = {str(q).lower() for q in parameter.qualifiers or []}
    spaces.add(str(getattr(declared, "address_space", None)).lower())
    if not spaces & _WORKGROUP:
        return None, False
    if isinstance(declared, A.PointerType):
        return declared.pointee_type, True
    if isinstance(declared, A.ReferenceType):
        return declared.referenced_type, False
    return None, False


def _element_bytes(views, element):
    """The least number of bytes between two elements that a pointer to ``element`` steps by."""
    value = type_from_node(element)
    if value is not None and value.lanes == 3:
        # ``packed_float3*`` steps by 12 bytes, and CrossGL's type does not tell it from ``float3*``.
        return 3 * max(value.bits, 8) // 8
    return views.stride(views.shape(element))


def _int(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _free_ids(program):
    """The specialization ids that the program and its host-chosen workgroup size leave free, in order."""
    used = program_specialization_ids(program) | set(host_workgroup_size_ids(program))
    yield from (number for number in count() if number not in used)


def declare_host_threadgroup_memory(program, target, source="") -> None:
    """Declare the threadgroup memory arguments of the compute entries of ``program`` in the kernel."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return
    stages = getattr(program, "stages", None) or {}
    entries = {id(getattr(stage, "entry_point", None)) for stage in stages.values()}
    views = ViewWords(program, layout_rules(source), False)
    ids = _free_ids(program)
    for function in list(iter_functions(program)):
        if not isinstance(function.body, A.BlockNode) or not (
            id(function) in entries or function_stage_name(function) == "compute"
        ):
            continue
        found = [(p, *_threadgroup_type(p)) for p in function.parameters or []]
        found = [item for item in found if item[1] is not None]
        sized = [item for item in found if item[2]]
        try:
            strides = {p.name: _element_bytes(views, t) for p, t, _ in sized}
        except _ViewError:
            continue
        declared = []
        for parameter, value_type, pointer in found:
            if pointer:
                share = _DEVICE_BYTES // len(sized) // 16 * 16
                size = _size_constant(program, function, parameter, share, ids)
                stride = strides[parameter.name]
                if stride != 1:
                    size = A.BinaryOpNode(size, "/", _int(stride))
                value_type = A.ArrayType(value_type, size)
            declared.append(
                A.VariableNode(parameter.name, value_type, qualifiers=["threadgroup"])
            )
        if declared:
            function.parameters = [
                p
                for p in function.parameters
                if not any(p is item[0] for item in found)
            ]
            function.body.statements = [*declared, *function.body.statements]


def _size_constant(program, function, parameter, default, ids):
    """Declare the constant that holds the size of ``parameter`` in bytes, and return a use of it.

    It takes the next one of ``ids``.
    """
    name = _unique(f"{function.name}_{parameter.name}_bytes", _global_names(program))
    constant = A.VariableNode(
        name,
        A.PrimitiveType("int"),
        _int(default),
        qualifiers=["const"],
        attributes=[A.AttributeNode("constant_id", [_int(next(ids))])],
    )
    program.global_variables = [*(program.global_variables or []), constant]
    return A.IdentifierNode(name)
