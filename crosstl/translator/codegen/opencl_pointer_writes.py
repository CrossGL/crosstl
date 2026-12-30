"""Which pointer parameters the functions of a program write through.

CrossGL's ``ptr<T>`` does not say whether a function only reads through it. OpenCL C output passes a read-only buffer to
such a parameter, unless the function, or one it hands the pointer to, writes through it.
"""

from __future__ import annotations

from .. import ast as A
from .opencl_refusals import OpenCLLoweringRefused
from .opencl_resources import _walk, call_name

__all__ = ["pointer_sources", "written_pointer_parameters"]

_READING_CALLS = frozenset({"buffer_load", "buffer_length", "length", "arrayLength"})
_WRITTEN_MODES = frozenset({"out", "inout"})


def _root(node):
    """The variable that a place or an address is computed from, or ``None``."""
    while node is not None and not isinstance(node, A.IdentifierNode):
        if isinstance(node, A.ArrayAccessNode):
            node = node.array_expr
        elif isinstance(node, A.MemberAccessNode):
            node = node.object_expr
        elif isinstance(node, A.PointerAccessNode):
            node = node.pointer_expr
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("*", "&"):
            node = node.operand
        elif isinstance(node, A.CastNode):
            node = node.expression
        elif isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
            left = _root(node.left)
            return _root(node.right) if left is None else left
        else:
            return None
    return None if node is None else node.name


_VALUE_TYPES = (A.PrimitiveType, A.VectorType, A.MatrixType)


def _values(function):
    """The variables of ``function`` that hold a number, a vector or a matrix, and so never an address."""
    declared = {}
    for parameter in function.parameters or []:
        declared.setdefault(parameter.name, []).append(parameter.param_type)
    for node in _walk(function.body):
        if isinstance(node, A.VariableNode):
            declared.setdefault(node.name, []).append(node.var_type)
    return {
        name
        for name, types in declared.items()
        if all(isinstance(kind, _VALUE_TYPES) for kind in types)
    }


def pointer_sources(function):
    """The variables whose addresses each variable of ``function`` is assigned, itself or through another one."""
    sources = {}
    for node in _walk(function.body):
        if isinstance(node, A.AssignmentNode):
            if isinstance(node.target, A.IdentifierNode):
                sources.setdefault(node.target.name, set()).add(_root(node.value))
        elif isinstance(node, A.VariableNode) and node.initial_value is not None:
            sources.setdefault(node.name, set()).add(_root(node.initial_value))
    for name in sources:
        pending = list(sources[name])
        while pending:
            new = sources.get(pending.pop(), set()) - sources[name]
            sources[name] |= new
            pending.extend(new)
    return {name: roots - {name, None} for name, roots in sources.items()}


def _writes(function, functions, written):
    """The names that the body of ``function`` writes through, with the pointers its locals are copies of."""
    names, copies = set(), {}
    for node in _walk(function.body):
        if isinstance(node, A.AssignmentNode):
            if isinstance(node.target, A.IdentifierNode):
                copies.setdefault(node.target.name, set()).add(_root(node.value))
            else:
                names.add(_root(node.target))
        elif isinstance(node, A.VariableNode) and node.initial_value is not None:
            copies.setdefault(node.name, set()).add(_root(node.initial_value))
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            if not isinstance(node.operand, A.IdentifierNode):
                names.add(_root(node.operand))
        elif isinstance(node, A.AtomicOpNode):
            names.add(_root(node.target))
        elif isinstance(node, A.FunctionCallNode):
            try:
                name = call_name(node)
            except OpenCLLoweringRefused:
                name = None
            for index, argument in enumerate(node.arguments or []):
                if name in functions:
                    if (name, index) in written:
                        names.add(_root(argument))
                elif name not in _READING_CALLS and (
                    isinstance(argument, A.IdentifierNode)
                    or (isinstance(argument, A.UnaryOpNode) and argument.operator == "&")
                    or (index == 0 and str(name).lower().startswith(("atomic", "buffer_")))
                ):  # fmt: skip
                    names.add(_root(argument))
    values = _values(function)
    names -= values
    for name in values:
        copies.pop(name, None)
    size = -1
    while size != len(names):
        size = len(names)
        for name in list(names):
            names |= copies.get(name, set())
    return names


def written_pointer_parameters(functions):
    """``(function name, index)`` of each parameter of ``functions``, by name, that is written through."""
    written = {
        (name, index)
        for name, function in functions.items()
        for index, parameter in enumerate(function.parameters or [])
        if _WRITTEN_MODES & set(getattr(parameter, "qualifiers", None) or [])
    }
    size = -1
    while size != len(written):
        size = len(written)
        for name, function in functions.items():
            if getattr(function, "body", None) is None:
                continue
            names = _writes(function, functions, written)
            written |= {
                (name, index)
                for index, parameter in enumerate(function.parameters or [])
                if parameter.name in names
            }
    return written
