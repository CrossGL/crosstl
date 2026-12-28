"""Threadgroup memory whose size the host sets, on targets that fix it in the shader.

A Metal kernel takes threadgroup memory as an argument, ``threadgroup float* scratch [[threadgroup(0)]]``, and the host
gives its size in bytes with ``setThreadgroupMemoryLength:atIndex:``. Vulkan, WebGPU, Slang and Direct3D declare
workgroup memory in the shader. A specialization constant may size it there, so the host still chooses:

.. code-block:: c

    @ constant_id(0) const int sort_scratch_bytes = 16384;
    void sort() { threadgroup float scratch[sort_scratch_bytes / 4]; ... }

The constant is named after the kernel and the argument, and counts bytes as Metal does. By default the arguments of a
kernel share the 16,384 bytes that every Vulkan and WebGPU device has. HLSL has no specialization constants: its output
declares each one as a ``static const``, whose value the host replaces when it compiles a variant. Rust output declares
the arrays with the length that the default gives.

OpenGL output declares such an argument itself, as an array of its element type whose length is a macro that the host
defines, ``CROSSGL_THREADGROUP_<kernel>_<argument>_EXTENT`` (``codegen/opengl_workgroup_pointers.py``). Where the
kernel reads the memory as another type, :func:`declare_macro_sized_memory` declares it here with the same macro, and
:mod:`.memory_pointers` turns it into words.
"""

from __future__ import annotations

import re
from itertools import count

from .. import ast as A
from ..codegen.host_workgroup_size_ids import (
    allocate_host_workgroup_size_ids,
    program_specialization_ids,
)
from ..codegen.stage_utils import function_stage_name
from .compute_entry_values import _global_names, _unique
from .hub_types import iter_functions, type_from_node
from .memory_views import ViewWords, _ViewError, layout_rules

__all__ = [
    "EXTENT_MACROS",
    "TARGETS",
    "declare_host_threadgroup_memory",
    "declare_macro_sized_memory",
]

TARGETS = frozenset({"directx", "hlsl", "rust", "slang", "vulkan", "spirv", "wgsl"})
_WORKGROUP = frozenset({"threadgroup", "workgroup", "groupshared", "shared"})
_DEVICE_BYTES = 16384
# The program's annotation that names the arrays sized by a macro: ``{macro: kernel_argument}``.
EXTENT_MACROS = "threadgroup_extent_macros"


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
    used = program_specialization_ids(program)
    used.update(allocate_host_workgroup_size_ids(used))
    yield from (number for number in count() if number not in used)


def declare_host_threadgroup_memory(program, target, source="") -> None:
    """Declare the threadgroup memory arguments of the compute entries of ``program`` in the kernel."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return
    views = ViewWords(program, layout_rules(source), False)
    ids = _free_ids(program)
    for function, found in _entry_arguments(program):
        sized = [item for item in found if item[2]]
        try:
            strides = {p.name: _element_bytes(views, t) for p, t, _ in sized}
        except _ViewError:
            continue
        sizes = {}
        for parameter, _type, _pointer in sized:
            share = _DEVICE_BYTES // len(sized) // 16 * 16
            stride = strides[parameter.name]
            if target == "rust":
                sizes[parameter.name] = _int(share // stride)
                continue
            size = _size_constant(program, function, parameter, share, ids)
            if stride != 1:
                size = A.BinaryOpNode(size, "/", _int(stride))
            sizes[parameter.name] = size
        _declare(function, found, sizes)


def declare_macro_sized_memory(program) -> bool:
    """Declare the threadgroup pointers of the compute entries of ``program`` as arrays that a macro sizes.

    Returns whether there was one.
    """
    changed = False
    for function, found in list(_entry_arguments(program)):
        sizes = {
            parameter.name: _extent_macro(program, function, parameter)
            for parameter, _type, pointer in found
            if pointer
        }
        if sizes:
            changed = True
            _declare(function, [item for item in found if item[2]], sizes)
    return changed


def _entry_arguments(program):
    """Each compute entry with threadgroup arguments, and ``(argument, type, whether it is a pointer)`` of each."""
    stages = getattr(program, "stages", None) or {}
    entries = {id(getattr(stage, "entry_point", None)) for stage in stages.values()}
    for function in list(iter_functions(program)):
        if isinstance(function.body, A.BlockNode) and (
            id(function) in entries or function_stage_name(function) == "compute"
        ):
            found = [(p, *_threadgroup_type(p)) for p in function.parameters or []]
            found = [item for item in found if item[1] is not None]
            if found:
                yield function, found


def _declare(function, found, sizes):
    """Declare the arguments ``found`` in the body of ``function``, the pointers with the number of elements given."""
    declared = []
    for parameter, value_type, pointer in found:
        if pointer:
            value_type = A.ArrayType(value_type, sizes[parameter.name])
        declared.append(
            A.VariableNode(parameter.name, value_type, qualifiers=["threadgroup"])
        )
    dropped = {id(item[0]) for item in found}
    function.parameters = [p for p in function.parameters if id(p) not in dropped]
    function.body.statements = [*declared, *function.body.statements]


def _extent_macro(program, function, parameter):
    """The macro that holds the number of elements of ``parameter``."""
    words = re.sub(r"[^A-Za-z0-9]+", "_", f"{function.name}_{parameter.name}")
    macros = program.annotations.setdefault(EXTENT_MACROS, {})
    base = f"CROSSGL_THREADGROUP_{words.strip('_').upper()}_EXTENT"
    names = (f"{base}_{number}" for number in count(2))
    macro = base if base not in macros else next(n for n in names if n not in macros)
    macros[macro] = f"{function.name}_{parameter.name}"
    return A.IdentifierNode(macro)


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
