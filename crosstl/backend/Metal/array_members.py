"""Import the member functions of an MSL ``array<T, N>``.

``metal::array<T, N>`` declares ``constexpr size_t size()``, ``max_size()`` and ``constexpr bool empty()``, and
``front()``, ``back()`` and ``data()`` (``<metal_array>``; Metal Shading Language specification 4.1, section 2.13).
CrossGL imports the array as ``T[N]``, which has no member functions, and the importer copied each call verbatim,
so ``a.size()`` reached HLSL as a member reference on ``float [4]``, which DXC rejects, and GLSL and SPIR-V output
likewise. The importer now writes:

* ``size()`` and ``max_size()`` as ``N`` in ``uint``, the importer's spelling of ``size_t`` in an expression;
* ``empty()`` as ``N == 0``;
* ``front()`` as ``a[0]`` and ``back()`` as ``a[N - 1]``, which are references in MSL and lvalues here.

* ``data()`` as the pointer to the first element, ``&a[0]``, whose address space is the array's.

A call on an array whose extent is not a constant the importer can evaluate is refused, except for ``data()``.
"""

from __future__ import annotations

from ..common_ast import ArrayAccessNode, FunctionCallNode, UnaryOpNode

__all__ = [
    "array_data_pointer",
    "import_array_member_call",
    "returned_array",
    "strip_type_qualifiers",
]

_CONSTANT_MEMBERS = frozenset({"size", "max_size", "empty"})
_ELEMENT_MEMBERS = frozenset({"front", "back"})
_MEMBERS = _CONSTANT_MEMBERS | _ELEMENT_MEMBERS | {"data"}
_QUALIFIERS = ("const ", "constant ", "device ", "thread ", "threadgroup ")


def strip_type_qualifiers(metal_type):
    """``metal_type`` without its address space, ``const`` and reference."""
    text = str(metal_type or "").strip()
    changed = True
    while changed:
        changed = False
        for qualifier in _QUALIFIERS:
            if text.startswith(qualifier):
                text = text[len(qualifier) :].strip()
                changed = True
        if text.endswith("&"):
            text = text[:-1].strip()
            changed = True
        elif text.endswith(" const"):
            text = text[: -len(" const")].strip()
            changed = True
    return text


def _array_type_parts(codegen, expr):
    """The element type and extent of the ``array<T, N>`` whose member ``expr`` calls, and its type; or ``None``."""
    metal_type = strip_type_qualifiers(codegen.expression_metal_type(expr.object))
    parts = codegen.metal_array_type_parts(codegen.resolve_type_alias(metal_type))
    return None if parts is None else (*parts, metal_type)


def array_data_pointer(codegen, expr):
    """The expression ``&a[0]`` for the call ``a.data()`` of an ``array<T, N>``, or None for any other call."""
    if getattr(expr, "method", None) != "data" or getattr(expr, "args", None):
        return None
    if _array_type_parts(codegen, expr) is None:
        return None
    return UnaryOpNode("&", ArrayAccessNode(expr.object, "0"))


def returned_array(codegen, expr):
    """The call ``f()`` of ``f().data()`` and the type of the pointer, where ``f`` returns an ``array<T, N>``, or None.

    The elements live until the end of the expression, so the pointer is only good as an argument.
    """
    if getattr(expr, "method", None) != "data" or getattr(expr, "args", None):
        return None
    if not isinstance(expr.object, FunctionCallNode):
        return None
    parts = _array_type_parts(codegen, expr)
    return None if parts is None else (expr.object, f"thread {parts[0]}*")


def import_array_member_call(codegen, expr, is_main=False):
    """CrossGL for a member call on an ``array<T, N>`` value, or None for any other method call."""
    method = getattr(expr, "method", None)
    if method not in _MEMBERS or getattr(expr, "args", None):
        return None
    if method == "data":
        pointer = array_data_pointer(codegen, expr)
        return (
            None if pointer is None else codegen.generate_expression(pointer, is_main)
        )
    parts = _array_type_parts(codegen, expr)
    if parts is None:
        return None
    _element, extent, metal_type = parts
    value = codegen.evaluate_concrete_array_extent(
        codegen.substitute_template_value_text(extent)
    )
    if value is None:
        return codegen.refuse_import(
            f"array {method}(): the extent '{extent}' of '{metal_type}' is not a constant the importer can "
            "evaluate"
        )
    if method == "empty":
        return "true" if value == 0 else "false"
    if method in _CONSTANT_MEMBERS:
        return f"{value}u"
    if value == 0:
        return codegen.refuse_import(
            f"array {method}(): '{metal_type}' has no elements"
        )
    obj = codegen.generate_postfix_operand(expr.object, is_main)
    return f"{obj}[{0 if method == 'front' else value - 1}]"
