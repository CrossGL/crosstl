"""Attributes that only guide the source compiler.

The Metal and CUDA compilers are built on Clang, so shaders write GNU and C++ attributes that change neither the value
a declaration has nor where it is stored: ``__attribute__((always_inline))`` on a helper, ``[[nodiscard]]`` on a
function. CrossGL keeps them, but a generator reads an attribute it does not know as a binding semantic, which Metal
output refused and other output copied. :func:`drop_compiler_hints` removes them from functions and their parameters.
An attribute that changes a layout (``packed``, ``aligned``) or a call is not one of them, and the generators handle
``maybe_unused`` themselves.
"""

from .. import ast as A
from .declared_types import _nodes

__all__ = ["drop_compiler_hints", "is_compiler_hint"]

_COMPILER_HINTS = frozenset(
    {
        "always_inline",
        "artificial",
        "cold",
        "const",
        "deprecated",
        "flatten",
        "gnu_inline",
        "hot",
        "leaf",
        "minsize",
        "nodebug",
        "nodiscard",
        "noinline",
        "nothrow",
        "optimize",
        "optnone",
        "pure",
        "unused",
        "used",
        "visibility",
        "warn_unused_result",
    }
)


def is_compiler_hint(name: str) -> bool:
    """Whether the attribute ``name``, as in ``always_inline`` or ``gnu::__cold__``, only guides the compiler."""
    namespace, _, name = "".join(name.split()).rpartition("::")
    if namespace.strip("_") not in ("", "gnu", "clang"):
        return False
    if name.startswith("__") and name.endswith("__"):
        name = name[2:-2]
    return name in _COMPILER_HINTS


def _without_hints(attributes):
    return [
        attribute
        for attribute in attributes
        if not is_compiler_hint(str(getattr(attribute, "name", "")))
    ]


def drop_compiler_hints(program, target):
    """Remove the compiler hints from the functions of ``program`` and their parameters, unless ``target`` is CrossGL."""
    if str(target or "").lower() in ("cgl", "crossgl"):
        return
    for node in _nodes(program):
        if not isinstance(node, A.FunctionNode):
            continue
        for declaration in (node, *(node.parameters or ())):
            if getattr(declaration, "attributes", None):
                declaration.attributes = _without_hints(declaration.attributes)
