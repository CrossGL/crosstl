"""``__func__`` in CUDA and HIP functions: the name of the function as text ([dcl.fct.def.general]p8).

CrossGL has no such variable. The name is written out before templates and member functions get names of their own, so a
template says ``launch`` and not ``launch_4``, as C++ does.
"""

from __future__ import annotations

from ..common_ast import FunctionCallNode, FunctionNode, StructNode
from .record_types import walk

__all__ = ["write_function_names"]

_NAMES = frozenset({"__func__", "__FUNCTION__"})


def write_function_names(program):
    """Write the name of each function of ``program`` in place of its ``__func__``."""
    for field in ("functions", "kernels", "statements", "structs"):
        for item in getattr(program, field, None) or []:
            if isinstance(item, (FunctionNode, StructNode)):
                for function in walk(item):
                    if isinstance(function, FunctionNode):
                        _write(function, function.body)


def _write(function, body):
    # A function in it is named in its own turn, and a lambda expression is the call operator of its closure type.
    text = f'"{str(function.name).rsplit("::", 1)[-1]}"'
    inner = set()
    for found in walk(body):
        if isinstance(found, FunctionNode):
            inner.update(id(node) for node in walk(found))
        elif isinstance(found, FunctionCallNode) and found.name == "lambda":
            nodes = [node for node in walk(found) if id(node) not in inner]
            inner.update(id(node) for node in nodes)
            _name(nodes, '"operator()"')
    _name([node for node in walk(body) if id(node) not in inner], text)


def _name(nodes, text):
    for node in nodes:
        for field, value in vars(node).items():
            if isinstance(value, str) and value in _NAMES:
                setattr(node, field, text)
            elif isinstance(value, list):
                value[:] = [
                    text if isinstance(item, str) and item in _NAMES else item
                    for item in value
                ]
