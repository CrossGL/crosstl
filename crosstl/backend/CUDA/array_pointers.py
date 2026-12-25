"""Parameters that point to arrays, ``float (*rows)[3]``, in CUDA, HIP and OpenCL C functions.

A parameter declared ``float rows[][3]`` has this very type (C99 6.7.5.3 paragraph 7, C++17 [dcl.fct]/5), and
:mod:`.array_parameters` imports that spelling. :func:`index_array_pointers` therefore writes such a parameter as the
array and what the function does with the pointer as subscripts: ``*rows`` is ``rows[0]`` and ``*(rows + i)`` is
``rows[i]`` ([expr.sub]). A function that moves the pointer, or keeps it, has no such form and is refused.
"""

from __future__ import annotations

import re

from ..common_ast import (
    ArrayAccessNode,
    ASTNode,
    BinaryOpNode,
    FunctionCallNode,
    UnaryOpNode,
    VariableNode,
)
from .reference_parameters import (
    _parameter_name,
    _parameter_type,
    _parameters,
    _program_parts,
)

__all__ = [
    "ArrayPointerUnsupportedError",
    "index_array_pointers",
    "pointed_array",
    "point_to_kernel_arrays",
]

_POINTER_TO_ARRAY = re.compile(
    r"(?P<element>.+?)\s*\(\s*\*\s*\)\s*(?P<extents>(?:\[[^\[\]]+\])+)"
)


_KERNEL_ARRAY = re.compile(
    r"(?P<element>[^*&\[\]()]+?)\s*\[[^\[\]]*\]\s*(?P<extents>(?:\[[^\[\]]+\])*)"
)


def pointed_array(text):
    """The array type that ``text``, a pointer to arrays, points to (``float[3]``), or ``None``."""
    match = _POINTER_TO_ARRAY.fullmatch(str(text).strip())
    return match and f"{match['element'].strip()}{match['extents']}"


def point_to_kernel_arrays(program) -> None:
    """Write a kernel parameter that is declared as an array as the pointer it is adjusted to ([dcl.fct]/5)."""
    for function in _program_parts(program)[0]:
        if type(function).__name__ != "KernelNode":
            continue
        for parameter in _parameters(function):
            match = _KERNEL_ARRAY.fullmatch(_parameter_type(parameter).strip())
            if match is not None:
                extents = match["extents"]
                text = f"{match['element']} {f'(*){extents}' if extents else '*'}"
                _set_type(parameter, text)


def _set_type(parameter, text):
    if isinstance(parameter, dict):
        parameter["type"] = text
    else:
        parameter.vtype = text


class ArrayPointerUnsupportedError(ValueError):
    """A use of a pointer to an array that has no array form."""

    project_diagnostic_code = "project.translate.array-pointer-unsupported"

    def __init__(self, function, name):
        self.missing_capabilities = ("source.pointer-to-array",)
        super().__init__(
            f"'{name}' in '{function}' points to arrays, and the function moves the pointer or keeps it; CrossGL can "
            "read and write the arrays through subscripts only"
        )


def _is_name(node, name) -> bool:
    if isinstance(node, str):
        return node.strip() == name
    return (
        type(node) is VariableNode
        and node.name == name
        and not getattr(node, "vtype", "")
    )


def _index(node, name):
    """The index of the array that the pointer expression ``node`` points to, or ``None``."""
    if _is_name(node, name):
        return "0"
    if isinstance(node, BinaryOpNode) and node.op == "+":
        if _is_name(node.left, name):
            return node.right
        if _is_name(node.right, name):
            return node.left
    return None


class _ArrayPointer:
    def __init__(self, function, name):
        self.function, self.name = function, name
        # Whether a call gets a moved pointer, ``rows + 1``, which an array has no form for.
        self.moved = False

    def rewrite(self, node, held=False):
        """``node`` with the uses of the pointer as subscripts; ``held`` for a place that takes the pointer itself."""
        if _is_name(node, self.name):
            if not held:
                raise ArrayPointerUnsupportedError(self.function.name, self.name)
            return node
        if isinstance(node, UnaryOpNode) and node.op == "*":
            index = _index(node.operand, self.name)
            if index is not None:
                return ArrayAccessNode(self.name, self.rewrite(index))
        if isinstance(node, list):
            node[:] = [self.rewrite(item) for item in node]
        elif isinstance(node, tuple):
            return tuple(self.rewrite(item) for item in node)
        elif isinstance(node, ASTNode):
            for field, value in list(vars(node).items()):
                if isinstance(node, ArrayAccessNode) and field == "array":
                    setattr(node, field, self.rewrite(value, held=True))
                elif isinstance(node, FunctionCallNode) and field in (
                    "args",
                    "arguments",
                ):
                    if isinstance(value, list):
                        value[:] = [self.argument(item) for item in value]
                elif isinstance(value, (ASTNode, list, tuple)) or (
                    isinstance(value, str) and field in _OPERANDS
                ):
                    setattr(node, field, self.rewrite(value))
        return node

    def argument(self, node):
        """An argument of a call, which may be the pointer or the pointer moved by a number of arrays."""
        if _is_name(node, self.name) or _index(node, self.name) is None:
            return self.rewrite(node, held=True)
        self.moved = True
        side = "right" if _is_name(node.left, self.name) else "left"
        setattr(node, side, self.rewrite(getattr(node, side)))
        return node


# The fields that hold an operand, which the parsers write as text where it is a plain name.
_OPERANDS = frozenset(
    {
        "left",
        "right",
        "operand",
        "value",
        "condition",
        "index",
        "object",
        "expression",
        "true_expr",
        "false_expr",
    }
)


def index_array_pointers(program) -> set:
    """Write each parameter of ``program`` that points to arrays as the array of them.

    Returns ``(id(function), name)`` of each parameter that a function passes on moved, which stays a pointer.

    A kernel parameter keeps its type, from which the importer declares the buffer.
    """
    moved = set()
    for function in _program_parts(program)[0]:
        for parameter in _parameters(function):
            match = _POINTER_TO_ARRAY.fullmatch(_parameter_type(parameter).strip())
            if match is None:
                continue
            text = f"{match['element']}[]{match['extents']}"
            if type(function).__name__ != "KernelNode":
                _set_type(parameter, text)
            pointer = _ArrayPointer(function, _parameter_name(parameter))
            function.body = pointer.rewrite(getattr(function, "body", None))
            if pointer.moved:
                moved.add((id(function), pointer.name))
    return moved
