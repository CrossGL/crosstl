"""Comparisons of two buffers, on targets whose shaders cannot see where a buffer is.

A Metal kernel can ask whether the host bound one buffer to two arguments. llama.cpp's softmax reads its mask only
when it is another buffer than the values::

    device const T * pmask = src1 != src0 ? (device const T *) (src1 + offset) : nullptr;

HLSL, GLSL, SPIR-V, WGSL, Slang and Rust have no address to compare, but the host knows the answer when it makes the
pipeline. The comparison reads a specialization constant instead, named after the kernel and the two arguments:

.. code-block:: c

    @ constant_id(0) const bool softmax_src1_is_src0;

The host sets it to true when it binds the same memory to both. It has no default, so a pipeline that leaves it out
is refused where the target can tell. HLSL output reads the value from a macro, ``CROSSGL_SPECIALIZE_`` and the name.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.stage_utils import function_stage_name
from .compute_entry_values import _global_names, _unique
from .host_threadgroup_memory import _free_ids
from .hub_types import iter_functions
from .rewrite import child_slot_list, get_child, set_child

__all__ = ["TARGETS", "ask_host_for_buffer_identity"]

TARGETS = frozenset(
    {
        "directx",
        "hlsl",
        "opengl",
        "glsl",
        "webgl",
        "vulkan",
        "spirv",
        "wgsl",
        "slang",
        "rust",
    }
)
_BUFFERS = frozenset({"device", "constant", "storage", "uniform"})
_BUFFER_TYPES = frozenset({"StructuredBuffer", "RWStructuredBuffer"})


def ask_host_for_buffer_identity(program, target) -> int:
    """Read the comparisons of two buffer arguments from constants; returns how many it rewrote."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    stages = getattr(program, "stages", None) or {}
    entries = {id(getattr(stage, "entry_point", None)) for stage in stages.values()}
    rewrites = 0
    for function in list(iter_functions(program)):
        if function.body is None or not (
            id(function) in entries or function_stage_name(function) == "compute"
        ):
            continue
        buffers = _buffer_arguments(function)
        if len(buffers) > 1:
            constants = _IdentityConstants(program, function)
            rewrites += _rewrite(function.body, buffers, constants)
    return rewrites


def _buffer_arguments(function):
    """The names of the parameters that point at a buffer, wherever the body reads them."""
    names = set()
    for parameter in function.parameters or []:
        declared = parameter.param_type
        spaces = {str(q).lower() for q in parameter.qualifiers or []}
        spaces.add(str(getattr(declared, "address_space", None)).lower())
        pointer = isinstance(declared, A.PointerType) and spaces & _BUFFERS
        if pointer or getattr(declared, "name", None) in _BUFFER_TYPES:
            names.add(parameter.name)
    for node in function.body.walk():
        # A pointer that moves, or another variable of the name, is not the argument.
        if isinstance(node, A.VariableNode):
            names.discard(node.name)
        elif isinstance(node, A.AssignmentNode):
            names.discard(getattr(node.target, "name", None))
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
            names.discard(getattr(node.operand, "name", None))
    return names


class _IdentityConstants:
    """The constants that tell which arguments of ``function`` are one buffer."""

    def __init__(self, program, function):
        self.program, self.function = program, function
        self.names = {}

    def read(self, left, right):
        pair = frozenset((left, right))
        if pair not in self.names:
            name = _unique(
                f"{self.function.name}_{left}_is_{right}", _global_names(self.program)
            )
            number = A.LiteralNode(
                next(_free_ids(self.program)), A.PrimitiveType("int")
            )
            constant = A.VariableNode(
                name,
                A.PrimitiveType("bool"),
                qualifiers=["const"],
                attributes=[A.AttributeNode("constant_id", [number])],
            )
            self.program.global_variables = [
                *(self.program.global_variables or []),
                constant,
            ]
            self.names[pair] = name
        return A.IdentifierNode(self.names[pair])


def _rewrite(node, buffers, constants):
    rewrites = 0
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        names = _compared(child, buffers)
        if names is None:
            rewrites += _rewrite(child, buffers, constants)
            continue
        same = constants.read(*names)
        if child.operator == "!=":
            same = A.UnaryOpNode("!", same)
        set_child(node, field, key, same)
        rewrites += 1
    return rewrites


def _compared(node, buffers):
    """The two different buffer arguments that ``node`` compares, or ``None``."""
    if not isinstance(node, A.BinaryOpNode) or node.operator not in ("==", "!="):
        return None
    names = [getattr(side, "name", None) for side in (node.left, node.right)]
    found = (
        all(isinstance(side, A.IdentifierNode) for side in (node.left, node.right))
        and set(names) <= buffers
        and names[0] != names[1]
    )
    return names if found else None
