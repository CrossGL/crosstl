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

A host of CUDA or Metal may also pass a null pointer for a buffer, and the kernel asks for that, as candle's do::

    if (info == nullptr || is_contiguous(num_dims, dims, strides)) { ... }

These targets always bind a buffer, so the host answers with a constant here too: true where the source's host would
have passed a null pointer.

.. code-block:: c

    @ constant_id(0) const bool fill_info_is_null;

Metal's ``is_null_texture(prev)`` reads such a constant too, ``scatter_prev_is_null``. HLSL needs none: a register with
no texture has a size of 0 there.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.stage_utils import function_stage_name
from .compute_entry_values import _global_names, _unique
from .helper_null_buffers import answer_helpers, unmoved
from .host_threadgroup_memory import _free_ids
from .hub_types import call_name, iter_functions
from .opaque_structs import _is_opaque
from .rewrite import child_slot_list, get_child, set_child

__all__ = ["TARGETS", "ask_host_about_buffers"]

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
_SIZE_TELLS_NULL_TEXTURES = frozenset({"directx", "hlsl"})
_NULL_TEXTURE = "is_null_texture"
_BUFFER_TYPES = frozenset({"StructuredBuffer", "RWStructuredBuffer"})


# Where a pointer is taken for a truth value: whether it is not null.
_CONDITIONS = (A.IfNode, A.ForNode, A.WhileNode, A.DoWhileNode, A.TernaryOpNode)


def ask_host_about_buffers(program, target) -> int:
    """Read from constants whether buffer arguments are the same or null; returns how many questions it rewrote."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    stages = getattr(program, "stages", None) or {}
    entries = {id(getattr(stage, "entry_point", None)) for stage in stages.values()}
    functions = list(iter_functions(program))
    textures = target not in _SIZE_TELLS_NULL_TEXTURES and all(
        function.name != _NULL_TEXTURE for function in functions
    )
    # Every entry adds constants to the same module. Reserve the host's three size
    # ids once and draw from the remaining ids in order, including in helpers.
    ids = _free_ids(program)
    kernels = {}
    global_buffers = None
    for function in functions:
        if function.body is None or not (
            id(function) in entries or function_stage_name(function) == "compute"
        ):
            continue
        if global_buffers is None:
            # CUDA, HIP and OpenCL declare kernel buffers in front of their functions.
            global_buffers = {
                item.name
                for item in program.global_variables or []
                if getattr(item.var_type, "name", None) in _BUFFER_TYPES
            }
        buffers = _buffer_arguments(global_buffers, function, textures)
        kernels[id(function)] = buffers, _HostConstants(program, function, ids)
    rewrites = answer_helpers(
        functions, kernels, _asks_for_null, _answer, _is_opaque if textures else None
    )
    helpers = {item.name: item for item in functions if item.body}
    for function in functions:
        buffers, constants = kernels.get(id(function), (None, None))
        if buffers:
            questions = list(_questions(function.body, buffers))
            if any(names[1] == "null" for _, _, _, names, _ in questions):
                constants.bound = _tested_by_helpers(helpers, function, buffers)
            rewrites += _rewrite(questions, constants)
    return rewrites


def _asks_for_null(function, name):
    return any(True for _ in _questions(function.body, {name}))


def _answer(function, name, answer):
    """Read the parameter ``answer`` of ``function`` where it asks whether its parameter ``name`` is null."""
    return _rewrite(list(_questions(function.body, {name})), _Answered(answer))


def _tested_by_helpers(helpers, function, buffers):
    """The names in ``buffers`` that ``function`` passes to a helper which compares its parameter with null.

    A helper takes every buffer for a bound one, so the constant of the kernel would contradict it.
    """
    found = set()
    for node in function.body.walk():
        if not isinstance(node, A.FunctionCallNode) or call_name(node) not in helpers:
            continue
        helper = helpers[call_name(node)]
        for parameter, argument in zip(helper.parameters or [], node.arguments):
            name = getattr(argument, "name", None)
            if name in buffers and any(_questions(helper.body, {parameter.name})):
                found.add(name)
    return found


def _buffer_arguments(global_buffers, function, textures):
    """Buffers and optional textures visible to this kernel after its parameters shadow module declarations."""
    names = global_buffers.copy()
    for parameter in function.parameters or []:
        declared = parameter.param_type
        spaces = {str(q).lower() for q in parameter.qualifiers or []}
        spaces.add(str(getattr(declared, "address_space", None)).lower())
        pointer = isinstance(declared, A.PointerType) and spaces & _BUFFERS
        array = isinstance(declared, A.ArrayType) and declared.size is None
        bound = array and any(a.name == "binding" for a in parameter.attributes or [])
        buffer = pointer or bound or getattr(declared, "name", None) in _BUFFER_TYPES
        if buffer or (textures and _is_opaque(declared)):
            names.add(parameter.name)
        else:
            names.discard(parameter.name)
    # A pointer that moves, or another variable of the name, is not the argument.
    return unmoved(function, names)


class _Answered:
    """The answer that a helper has as its parameter ``name``."""

    bound = frozenset()

    def __init__(self, name):
        self.name = name

    def read(self, _left, _right):
        return A.IdentifierNode(self.name)


class _HostConstants:
    """The constants that tell which arguments of ``function`` are one buffer, and which are null."""

    def __init__(self, program, function, ids):
        self.program, self.function = program, function
        self.ids = ids
        self.names = {}
        self.bound = set()  # The buffers that are never null.

    def read(self, left, right):
        """Whether the argument ``left`` is ``right``, another argument or "null"."""
        pair = frozenset((left, right))
        if pair not in self.names:
            name = _unique(
                f"{self.function.name}_{left}_is_{right}", _global_names(self.program)
            )
            number = A.LiteralNode(next(self.ids), A.PrimitiveType("int"))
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


def _rewrite(questions, constants):
    rewrites = 0
    for owner, field, key, names, same in questions:
        if names[1] == "null" and names[0] in constants.bound:
            continue
        answer = constants.read(*names)
        set_child(owner, field, key, answer if same else A.UnaryOpNode("!", answer))
        rewrites += 1
    return rewrites


def _questions(node, buffers):
    """``(parent, field, key, names, whether they are asked to be equal)`` of the comparisons below ``node``."""
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        names, same = _compared(child, buffers), False
        if names is not None:
            same = getattr(child, "operator", "==") == "=="
        elif (
            isinstance(child, A.IdentifierNode)
            and child.name in buffers
            and _is_condition(node, field)
        ):
            names = child.name, "null"
        if names is None:
            yield from _questions(child, buffers)
        else:
            yield node, field, key, names, same


def _compared(node, buffers):
    """The two different buffer arguments that ``node`` compares, or one and "null"; ``None`` for anything else."""
    if isinstance(node, A.FunctionCallNode) and call_name(node) == _NULL_TEXTURE:
        name = getattr(node.arguments[0], "name", None) if node.arguments else None
        return (name, "null") if name in buffers else None
    if not isinstance(node, A.BinaryOpNode) or node.operator not in ("==", "!="):
        return None
    names = [
        (
            side.name
            if isinstance(side, A.IdentifierNode)
            else "nullptr" if str(getattr(side, "value", None)) == "0" else None
        )
        for side in (node.left, node.right)
    ]
    found = [name for name in names if name in buffers]
    if len(found) == 1 and "nullptr" in names:
        return found[0], "null"
    return tuple(names) if len(set(found)) == 2 else None


def _is_condition(node, field):
    """Whether the child ``field`` of ``node`` is a truth value."""
    if isinstance(node, A.UnaryOpNode):
        return node.operator == "!"
    if isinstance(node, A.BinaryOpNode):
        return node.operator in ("&&", "||")
    if isinstance(node, A.VariableNode):
        return getattr(node.var_type, "name", None) == "bool"
    return isinstance(node, _CONDITIONS) and field == "condition"
