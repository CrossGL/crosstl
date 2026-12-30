"""``T(x)`` in the instances of a CUDA or HIP template whose ``T`` is a type of several words, such as ``unsigned int``.

The parser reads ``T(x)`` in a template as the call of a function ``T``. With one word for the type, ``float(x)``, the
call still says what is meant. ``unsigned int(x)`` is no call: :func:`write_type_calls` makes it the conversion that it
is ([expr.type.conv]p2), and ``T()`` the conversion of zero.
"""

from __future__ import annotations

from ..common_ast import CastNode, FunctionCallNode
from .record_types import walk

__all__ = ["write_type_calls"]

_WORDS = frozenset(
    {"unsigned", "signed", "char", "short", "int", "long", "double", "const"}
)


def write_type_calls(root) -> None:
    """Turn each call of a type of several words under ``root`` into a cast, in place."""
    for node in walk(root):
        if (
            not isinstance(node, FunctionCallNode)
            or not isinstance(node.name, str)
            or len(node.args or []) > 1
        ):
            continue
        words = node.name.split()
        if len(words) < 2 or not _WORDS.issuperset(words):
            continue
        cast = CastNode(" ".join(words), node.args[0] if node.args else "0")
        node.__class__ = CastNode
        node.__dict__.clear()
        node.__dict__.update(vars(cast))
