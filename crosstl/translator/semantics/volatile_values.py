"""``volatile`` on the values that a function holds itself: a parameter passed by value or a local variable.

No other thread and no host reaches such a value, so the qualifier changes no result. In C++ it asks the compiler to
keep each read and write, which programs use against a faulty optimization: PyTorch declares ``safe_mod(volatile T x,
U y)`` for Apple's compiler. GLSL has the qualifier for storage only, and the other targets have other compilers.
:func:`drop_volatile_values` removes it from parameters, except in the Metal output of a Metal program, where it keeps
its purpose. Most generators write locals without it. For OpenCL C, which refused them, and Metal it goes here.
"""

from __future__ import annotations

from .. import ast as A
from .atomic_volatile_memory import drop_volatile, is_named_volatile
from .builtin_input_reads import stage_entries
from .hub_types import iter_functions, iter_structs, type_from_node

__all__ = ["drop_volatile_values", "is_volatile_number"]

_KEEPS = frozenset({"", "cgl", "crossgl"})
_METAL = frozenset({"crossgl", "metal"})
_LOCALS = frozenset({"metal", "opencl"})
# A variable of a kernel in the memory that its threads share.
_SHARED = frozenset({"groupshared", "shared", "threadgroup", "workgroup"})


def is_volatile_number(declaration, kind) -> bool:
    """Whether ``declaration`` of the type ``kind`` is a volatile scalar held by its function."""
    number = type_from_node(kind)
    return number is not None and number.lanes == 1 and is_named_volatile(declaration)


def drop_volatile_values(program, target, source="") -> None:
    """Remove ``volatile`` from the parameters and locals of ``program`` that are values of their function."""
    target = str(target or "").lower()
    if target in _KEEPS or not isinstance(program, A.ShaderNode):
        return
    keeps = target == "metal" and str(source or "").lower() in _METAL
    structs = {struct.name for struct in iter_structs(program)}
    entries = {id(entry) for _, entry, _, _ in stage_entries(program)}
    for function in iter_functions(program):
        # The parameters of an entry point are its resources.
        parameters = [] if id(function) in entries else function.parameters or []
        values = [(parameter, parameter.param_type) for parameter in parameters]
        if target in _LOCALS and isinstance(function.body, A.BlockNode):
            values += [
                (node, node.var_type)
                for node in function.body.walk()
                if isinstance(node, A.VariableNode)
            ]
        for declaration, kind in values:
            if (
                is_named_volatile(declaration)
                and not _SHARED & {str(q).lower() for q in declaration.qualifiers or []}
                and _is_value(kind, structs)
                and not (keeps and is_volatile_number(declaration, kind))
            ):
                drop_volatile(declaration)


def _is_value(kind, structs):
    while isinstance(kind, A.ArrayType):
        kind = kind.element_type
    return type_from_node(kind) is not None or getattr(kind, "name", None) in structs
