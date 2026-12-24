"""The SIMD-group width a Metal kernel's threadgroup arrays are sized by.

Metal fixes the width of a pipeline's SIMD-groups for the device, and Apple GPUs run 32 threads in each. Kernels size
threadgroup arrays by it: ``threadgroup float partial[32]`` indexed by ``simdgroup_index_in_threadgroup`` holds one
element for each SIMD-group of up to 1,024 threads. A GLSL device chooses its own subgroup width, and one with 16
lanes runs 64 subgroups over the same threads, which write past the end of the array. One with 64 lanes leaves
elements unwritten that the kernel reads back (#4707).

:func:`require_metal_simd_group_width` therefore marks such a kernel ``@ WaveSize(32)``, the exact subgroup width GLSL
output already knows how to require: the shader declares the width for the host to check, and does nothing on a device
with another one. A kernel is marked when a threadgroup array it declares is indexed by a value computed from
``simdgroup_index_in_threadgroup`` or ``thread_index_in_simdgroup``, or both are passed to a function together,
unless the array has an element for every index any width can give. Software subgroups, which have
32 lanes themselves, meet the requirement without a check.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.ast_walk import walk_ast_values
from ..codegen.stage_utils import compute_local_size
from ..host_workgroup_size import HostDefinedWorkgroupSizeError
from .scoped_walk import program_stages

__all__ = ["require_metal_simd_group_width"]

METAL_SIMD_GROUP_WIDTH = 32
# Metal's largest threadgroup, and so the largest number of subgroups in one.
_MAX_THREADS = 1024
# GLSL's widest subgroup: gl_SubgroupEqMask has 128 bits (GL_KHR_shader_subgroup).
_MAX_LANES = 128
_INDEX_BUILTINS = {"gl_subgroupid": "group", "gl_subgroupinvocationid": "lane"}


def _attribute_names(node):
    return {
        str(getattr(attribute, "name", "")).lower()
        for attribute in getattr(node, "attributes", None) or []
    }


def _identifiers(node):
    return {
        value.name
        for value in walk_ast_values(node)
        if isinstance(value, A.IdentifierNode)
    }


def _threads(stage) -> int:
    """The number of threads in the stage's workgroup, or Metal's maximum when the host chooses it."""
    try:
        x, y, z = compute_local_size(getattr(stage, "execution_config", None))
        return int(x) * int(y) * int(z)
    except (HostDefinedWorkgroupSizeError, ValueError):
        return _MAX_THREADS


def _extents(type_node) -> list:
    extents = []
    while isinstance(type_node, A.ArrayType):
        size = type_node.size
        value = size.value if isinstance(size, A.LiteralNode) else size
        extents.append(value if isinstance(value, int) else None)
        type_node = type_node.element_type
    return extents


def _access(node):
    """The array name and the indexes, outermost first, of a subscript expression."""
    indexes = []
    while isinstance(node, A.ArrayAccessNode):
        indexes.append(node.index_expr)
        node = node.array_expr
    name = node.name if isinstance(node, A.IdentifierNode) else None
    return name, indexes[::-1]


def _derived_names(body, names) -> set:
    """``names`` and the local variables whose values are computed from them."""
    names = set(names)
    sources = []
    for node in walk_ast_values(body):
        if isinstance(node, A.VariableNode) and node.initial_value is not None:
            sources.append((node.name, _identifiers(node.initial_value)))
        elif isinstance(node, A.AssignmentNode) and isinstance(
            node.target, A.IdentifierNode
        ):
            sources.append((node.target.name, _identifiers(node.value)))
    grown = True
    while grown:
        grown = False
        for name, read in sources:
            if name not in names and read & names:
                names.add(name)
                grown = True
    return names


def _depends_on_the_width(function, threads) -> bool:
    limits = {"group": threads, "lane": min(threads, _MAX_LANES)}
    builtins = {}
    for parameter in getattr(function, "parameters", None) or []:
        for name in _attribute_names(parameter):
            if name in _INDEX_BUILTINS:
                builtins[parameter.name] = limits[_INDEX_BUILTINS[name]]
    if not builtins:
        return False
    body = getattr(function, "body", None)
    arrays = {
        node.name: _extents(node.var_type)
        for node in walk_ast_values(body)
        if isinstance(node, A.VariableNode)
        and "threadgroup" in (getattr(node, "qualifiers", None) or [])
        and isinstance(node.var_type, A.ArrayType)
    }
    if not arrays:
        return False
    derived = _derived_names(body, builtins)
    for node in walk_ast_values(body):
        if isinstance(node, A.FunctionCallNode):
            read = [_identifiers(argument) for argument in node.arguments]
            if any(
                isinstance(argument, A.IdentifierNode) and argument.name in arrays
                for argument in node.arguments
            ) and any(names & derived for names in read):
                return True
        if not isinstance(node, A.ArrayAccessNode):
            continue
        name, indexes = _access(node)
        for index, extent in zip(indexes, arrays.get(name, ())):
            if not _identifiers(index) & derived:
                continue
            limit = (
                builtins.get(index.name)
                if isinstance(index, A.IdentifierNode)
                else None
            )
            if limit is None or extent is None or extent < limit:
                return True
    return False


def require_metal_simd_group_width(program, source, target) -> None:
    """Require 32-lane subgroups of each Metal kernel whose threadgroup arrays are sized by them, in GLSL output."""
    if source != "metal" or target != "opengl":
        return
    for stage in program_stages(program):
        function = getattr(stage, "entry_point", None)
        kind = getattr(stage, "stage", None)
        if function is None or str(getattr(kind, "value", kind)).lower() != "compute":
            continue
        if _attribute_names(function) & {"wavesize", "hlsl_wavesize"}:
            continue
        if _depends_on_the_width(function, _threads(stage)):
            attribute = A.AttributeNode(
                "WaveSize",
                [A.LiteralNode(METAL_SIMD_GROUP_WIDTH, A.PrimitiveType("int"))],
            )
            function.attributes = [*(function.attributes or []), attribute]
