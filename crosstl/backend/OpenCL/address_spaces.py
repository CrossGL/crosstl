"""What the OpenCL C program tree says about the address space of a pointer, before the program is imported.

``get_fence``, ``to_global``, ``to_local`` and ``to_private`` (OpenCL C 3.0 sections 6.15.9 and 6.15.12.6) ask for
the address space of a generic pointer. :func:`resolve_address_space_functions` answers them where the declaration
of the pointer names one: ``get_fence`` is the fence flag of that space, and a conversion to the space the pointer is
in is the pointer itself. A comparison of ``to_global(&x)`` with a null pointer is decided the same way. Any other call stays, and is refused by name.
"""

from __future__ import annotations

import re

__all__ = [
    "declared_spaces",
    "node_kind",
    "pointer_space",
    "resolve_address_space_functions",
    "strings",
    "walk",
]

_LOCAL = re.compile(r"\b(?:__shared__|__local|local)\b")
_GLOBAL = re.compile(r"\b(?:__global__|__global|global|__constant__|constant)\b")

_CONVERSIONS = {"to_global": "global", "to_local": "local", "to_private": "private"}
_NULL = frozenset({"0", "NULL", "nullptr"})
_FENCES = {"global": "CLK_GLOBAL_MEM_FENCE", "local": "CLK_LOCAL_MEM_FENCE"}
# The flags as numbers, which they are everywhere but as an argument of a barrier or fence.
_FLAGS = {
    "CLK_LOCAL_MEM_FENCE": "1",
    "CLK_GLOBAL_MEM_FENCE": "2",
    "CLK_IMAGE_MEM_FENCE": "4",
}
_FENCE_CALL = re.compile(r"\w*(?:barrier|fence)")


def node_kind(node):
    return type(node).__name__


def walk(value):
    pending = [value]
    while pending:
        value = pending.pop()
        if isinstance(value, (list, tuple)):
            pending.extend(value)
        elif hasattr(value, "__dict__"):
            yield value
            pending.extend(vars(value).values())


def strings(value):
    pending = [value]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
        elif hasattr(value, "__dict__"):
            pending.extend(vars(value).values())


def declared_spaces(program, function):
    """Name -> the texts of the declarations of that name that ``function`` can see."""
    spaces = {}
    for name, text in _declarations(program, function):
        spaces.setdefault(name, set()).add(text)
    return spaces


def _declarations(program, function):
    """``(name, address space and type)`` of the function's parameters and of the variables it can see."""
    for parameter in function.params:
        if isinstance(parameter, dict):
            yield parameter.get("name"), str(parameter.get("type"))
        else:
            yield parameter.name, f"{parameter.vtype} {parameter.qualifiers}"
    for node in [*walk(function.body), *(program.statements or [])]:
        if node_kind(node) == "VariableNode" and getattr(node, "vtype", None):
            words = " ".join(map(str, getattr(node, "qualifiers", None) or []))
            yield node.name, f"{words} {node.vtype}"


def pointer_space(pointer, spaces):
    """``local`` or ``global`` when every declaration of the pointer's name says so, or ``None``."""
    kind = node_kind(pointer)
    if kind == "CastNode":
        text = str(pointer.target_type)
    elif kind == "BinaryOpNode":
        return pointer_space(pointer.left, spaces) or pointer_space(
            pointer.right, spaces
        )
    elif kind == "UnaryOpNode" and pointer.op == "&":
        texts = isinstance(pointer.operand, str) and spaces.get(pointer.operand)
        if texts and not any(
            "*" in t or _LOCAL.search(t) or _GLOBAL.search(t) for t in texts
        ):
            return "private"
        return pointer_space(pointer.operand, spaces)
    elif kind == "ArrayAccessNode":
        return pointer_space(pointer.array, spaces)
    else:
        name = pointer if isinstance(pointer, str) else getattr(pointer, "name", "")
        texts = spaces.get(name, set())
        text = next(iter(texts)) if len(texts) == 1 else ""
    if _LOCAL.search(text):
        return "local"
    return "global" if _GLOBAL.search(text) else None


def resolve_address_space_functions(program, *, native=False) -> int:
    """Replace the calls whose pointer has a declared address space, in place; returns how many."""
    functions = [
        node
        for node in program.statements or []
        if isinstance(getattr(node, "params", None), list)
        and getattr(node, "body", None) is not None
    ]
    names = {*_CONVERSIONS, "get_fence"} - {function.name for function in functions}
    count = 0

    def is_set(comparison, spaces):
        """Whether the conversion that ``comparison`` holds against a null pointer gives one, or ``None``."""
        for call, other in (
            (comparison.left, comparison.right),
            (comparison.right, comparison.left),
        ):
            if (
                node_kind(call) == "FunctionCallNode"
                and call.name in names & set(_CONVERSIONS)
                and len(call.args) == 1
                and str(other) in _NULL
            ):
                space = pointer_space(call.args[0], spaces)
                # The object of ``&x`` exists, and a pointer the host passes may be null.
                if space and node_kind(call.args[0]) == "UnaryOpNode":
                    return space == _CONVERSIONS[call.name]
        return None

    def resolved(value, spaces, in_fence=False):
        nonlocal count
        if isinstance(value, str):
            if in_fence or value not in _FLAGS:
                return value
            return _FLAGS[value]
        if isinstance(value, list):
            value[:] = [resolved(item, spaces, in_fence) for item in value]
        elif isinstance(value, tuple):
            value = tuple(resolved(item, spaces, in_fence) for item in value)
        elif hasattr(value, "__dict__"):
            is_call = node_kind(value) == "FunctionCallNode"
            name = value.name if is_call and isinstance(value.name, str) else ""
            is_fence = node_kind(value) == "SyncNode" or _FENCE_CALL.fullmatch(name)
            inside = in_fence or bool(is_fence)
            if not native and str(getattr(value, "op", "")) in ("==", "!="):
                known = is_set(value, spaces)
                if known is not None:
                    count += 1
                    return str(int(known == (value.op == "!=")))
            for field, held in list(vars(value).items()):
                if isinstance(held, (str, list, tuple)) or hasattr(held, "__dict__"):
                    setattr(value, field, resolved(held, spaces, inside))
            # Folding a matching conversion can leave (&object)[0]. Keep
            # the original place for both reads and writes on scalar targets.
            if (
                node_kind(value) == "ArrayAccessNode"
                and node_kind(value.array) == "UnaryOpNode"
                and value.array.op == "&"
                and str(value.index) in ("0", "0u", "0U")
            ):
                return value.array.operand
            # A barrier needs a flag at import time. Elsewhere retain actual
            # native pointer queries, including evaluations with side effects.
            if name in names and len(value.args) == 1:
                operand = value.args[0]
                # Preserve conversions on derived pointers in native code. A named pointer
                # already in the requested space needs no conversion for any target.
                if (
                    native
                    and not in_fence
                    and (name == "get_fence" or not isinstance(operand, str))
                ):
                    return value
                space = pointer_space(operand, spaces)
                if space in _FENCES and name == "get_fence":
                    count += 1
                    return _FENCES[space] if in_fence else _FLAGS[_FENCES[space]]
                if space and space == _CONVERSIONS.get(name):
                    count += 1
                    return value.args[0]
        return value

    wanted = names | set(_FLAGS)
    for function in functions:
        if not wanted.isdisjoint(strings(function.body)):
            resolved(function.body, declared_spaces(program, function))
    return count
