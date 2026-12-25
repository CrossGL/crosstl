"""The methods of Slang's ``Atomic<T>``, written as CrossGL's atomic functions.

``Atomic<int> count`` is an ``int`` that only atomic operations read and write. CrossGL has no such type: the functions
``atomicAdd``, ``atomicLoad`` and the others work on an ``int`` in a storage buffer or in workgroup memory.
"""

from __future__ import annotations

from .slang_object_nodes import ObjectProblem
from .slang_type_names import split_generic
from .SlangAst import CastNode, FunctionCallNode, MemberAccessNode, UnaryOpNode

__all__ = ["ATOMIC_METHODS", "atomic_call", "atomic_element"]

# Method -> (CrossGL function, values it takes before the memory order).
ATOMIC_METHODS = {
    "load": ("atomicLoad", 0),
    "store": ("atomicStore", 1),
    "exchange": ("atomicExchange", 1),
    "compareExchange": ("atomicCompareExchange", 2),
    "add": ("atomicAdd", 1),
    "sub": ("atomicAdd", 1),
    "min": ("atomicMin", 1),
    "max": ("atomicMax", 1),
    "and": ("atomicAnd", 1),
    "or": ("atomicOr", 1),
    "xor": ("atomicXor", 1),
    "increment": ("atomicAdd", 0),
    "decrement": ("atomicAdd", 0),
}
# Whether an operation of each memory order keeps the accesses before it, and those after it, on their side. CrossGL's
# atomic operations are relaxed, so a memory barrier in front of or behind the statement does that.
_FENCES = {
    "Relaxed": (False, False),
    "Acquire": (False, True),
    "Release": (True, False),
    "AcquireRelease": (True, True),
    "SeqCst": (True, True),
}
_OPERATORS = {
    "+=": "add",
    "-=": "sub",
    "&=": "and",
    "|=": "or",
    "^=": "xor",
}


def atomic_element(name) -> str | None:
    """``int`` for ``Atomic<int>``."""
    base, arguments = split_generic(name)
    return arguments[0] if base == "Atomic" and arguments else None


def atomic_call(method, target, arguments, element, importer):
    """The atomic function call for ``target.method(arguments)`` or a compound assignment of ``target``."""
    if method not in ATOMIC_METHODS:
        if method not in _OPERATORS:
            raise ObjectProblem(f"'{method}' on a value of type 'Atomic<{element}>'")
        method = _OPERATORS[method]
    name, count = ATOMIC_METHODS[method]
    for order in arguments[count:]:
        fences = (
            _FENCES.get(order.member) if isinstance(order, MemberAccessNode) else None
        )
        if fences is None:
            raise ObjectProblem(
                f"a memory order of 'Atomic<{element}>.{method}' that is not a member of MemoryOrder"
            )
        importer.fence(*fences)
    values = [importer.expression(item) for item in arguments[:count]]
    if len(values) < count:
        raise ObjectProblem(f"'Atomic<{element}>.{method}' with too few arguments")
    if method == "increment":
        values = [CastNode(element, "1")]
    elif method == "decrement":
        values = [CastNode(element, UnaryOpNode("-", "1"))]
    elif method == "sub":
        values = [CastNode(element, UnaryOpNode("-", values[0]))]
    else:
        # The method converts its arguments to the element type.
        values = [
            (item if importer.type_of(item) == element else CastNode(element, item))
            for item in values
        ]
    return FunctionCallNode(name, [target, *values])
