"""The calls of CrossGL's ``sizeof`` and the spelling of their operands.

:mod:`.sizeof_values` computes the sizes.
"""

from __future__ import annotations

from .. import ast as A

__all__ = [
    "NATIVE_SIZEOF_TARGETS",
    "SIZEOF_LAYOUTS",
    "SPECIALIZING_TARGETS",
    "is_sizeof_call",
    "literal_int",
    "operand_spelling",
    "sizes_type_parameters",
]

# Each ``sizeof`` spelling, with the layout it measures.
SIZEOF_LAYOUTS = {
    "sizeof": "portable",
    "metal_sizeof": "metal",
    "hlsl_sizeof": "hlsl",
}
NATIVE_SIZEOF_TARGETS = frozenset({"cuda", "hip"})
# Targets whose generators fold ``sizeof`` of a type parameter in each specialization (:mod:`..codegen.sizeof_calls`).
# The SPIR-V generator infers a specialization's types after binary16 and narrow integers are widened, so it would
# size ``half`` as four bytes.
SPECIALIZING_TARGETS = frozenset(
    {
        "metal",
        "directx",
        "hlsl",
        "dx11",
        "dx12",
        "d3d11",
        "d3d12",
        "opengl",
        "glsl",
        "webgl",
    }
)


def literal_int(node):
    if isinstance(node, int) and not isinstance(node, bool):
        return node
    if isinstance(node, A.LiteralNode) and not isinstance(node.value, bool):
        text = str(node.value).strip().rstrip("uU")
        if text.isdigit():
            return int(text)
    return None


def operand_spelling(type_value):
    """The CrossGL spelling of a type node, for diagnostics and for naming a type in a ``sizeof`` operand."""
    if isinstance(type_value, str):
        return type_value.strip()
    if isinstance(type_value, A.ArrayType):
        size = literal_int(type_value.size)
        if size is None and isinstance(type_value.size, A.IdentifierNode):
            size = type_value.size.name
        suffix = "" if size is None else size
        return f"{operand_spelling(type_value.element_type)}[{suffix}]"
    if isinstance(type_value, A.VectorType):
        return f"vec{type_value.size}<{operand_spelling(type_value.element_type)}>"
    if isinstance(type_value, A.MatrixType):
        return f"mat{type_value.cols}x{type_value.rows}<{operand_spelling(type_value.element_type)}>"
    if isinstance(type_value, A.NamedType) and type_value.generic_args:
        arguments = ", ".join(operand_spelling(arg) for arg in type_value.generic_args)
        return f"{type_value.name}<{arguments}>"
    return str(getattr(type_value, "name", type_value))


def is_sizeof_call(node) -> bool:
    callee = getattr(node, "function", None)
    return (
        isinstance(node, A.FunctionCallNode)
        and isinstance(callee, A.IdentifierNode)
        and callee.name in SIZEOF_LAYOUTS
    )


def sizes_type_parameters(function, target) -> bool:
    """Whether the generic ``function`` asks for a size that the generator for ``target`` can't tell in an instance."""
    layouts = {
        SIZEOF_LAYOUTS[node.function.name]
        for node in function.walk()
        if is_sizeof_call(node)
    }
    if target in NATIVE_SIZEOF_TARGETS:
        layouts.discard("portable")
    if target in SPECIALIZING_TARGETS:
        layouts &= {"hlsl"}
    return bool(layouts)
