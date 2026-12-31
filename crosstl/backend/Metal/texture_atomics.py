"""Atomic operations on the texels of Metal textures, and texture fences.

Metal 3.1 gives a ``texture1d``, ``texture1d_array``, ``texture2d``, ``texture2d_array``, ``texture3d`` or
``texture_buffer`` of ``int`` or ``uint`` with ``access::read_write`` the member functions ``atomic_load``,
``atomic_store``, ``atomic_exchange``, ``atomic_compare_exchange_weak`` and ``atomic_fetch_add`` and its kin (MSL 4.0
section 6.12). They take and return vectors of four components, of which only the first is stored: the pixel format has
one 32-bit channel. CrossGL has GLSL's ``imageAtomicAdd(image, coordinate, value)`` and its kin, which take and return
the scalar::

    uint4 old = t.atomic_fetch_add(p, uint4(3));  ->  uvec4 old = uvec4(imageAtomicAdd(t, p, 3u), 0, 0, 1);

``atomic_min`` and ``atomic_max`` change a texel of a texture of ``ulong``, whose pixel format is RG32Uint, and return
nothing. They are ``imageAtomicMin`` and ``imageAtomicMax`` of a ``u64image2D``.

GLSL, HLSL and SPIR-V need the format in the declaration. :func:`mark_atomic_textures` finds the textures of a program
that take part in atomic operations, also through the functions they are passed to, and the import writes ``@r32ui`` or
``@r32i`` behind them.

``texture.fence()`` makes a thread's writes visible to its own later reads. The invocations of the other languages see
their own writes in order, and the Metal generator writes the fences its output needs, so it imports as nothing.
"""

from __future__ import annotations

from typing import Any

from ..common_ast import MethodCallNode
from .texture_parameters import TextureParameters, root_variable

__all__ = [
    "TEXTURE_ATOMIC_METHODS",
    "atomic_texel_format",
    "generate_texture_atomic_support_code",
    "is_texture_fence",
    "mark_atomic_textures",
    "render_texture_atomic",
]

_FETCHES = {
    "atomic_fetch_add": "imageAtomicAdd",
    "atomic_fetch_sub": "imageAtomicAdd",
    "atomic_fetch_and": "imageAtomicAnd",
    "atomic_fetch_or": "imageAtomicOr",
    "atomic_fetch_xor": "imageAtomicXor",
    "atomic_fetch_min": "imageAtomicMin",
    "atomic_fetch_max": "imageAtomicMax",
    "atomic_exchange": "imageAtomicExchange",
}
_COMPARE = "atomic_compare_exchange_weak"
# The operations on a texel of two 32-bit channels, which is one 64-bit number.
_WIDE = {"atomic_min": "imageAtomicMin", "atomic_max": "imageAtomicMax"}
# The images that CrossGL changes atomically, with the size of their coordinates.
_IMAGES = {
    f"{kind}image{shape}": size
    for kind in "iu"
    for shape, size in (
        ("1D", 1),
        ("1DArray", 2),
        ("2D", 2),
        ("2DArray", 3),
        ("3D", 3),
        ("Buffer", 1),
    )
}
TEXTURE_ATOMIC_METHODS = frozenset(
    {*_FETCHES, *_WIDE, _COMPARE, "atomic_load", "atomic_store"}
)


def mark_atomic_textures(ast: Any) -> None:
    """Set ``atomic_texels`` on each texture parameter of ``ast`` whose texels some function changes atomically."""
    textures = TextureParameters(ast)
    changed = {
        (id(function), root_variable(node.object).name)
        for function in textures.functions
        for node in textures.nodes(function)
        if isinstance(node, MethodCallNode)
        and node.method in TEXTURE_ATOMIC_METHODS
        and root_variable(node.object)
    }
    # A texture and the parameters it is passed to have one format, whichever of them the atomic operation names.
    for key in textures.spread(changed):
        textures.of[key].atomic_texels = True


def atomic_texel_format(variable: Any, element_type: str) -> str:
    """The CrossGL format of ``variable`` where :func:`mark_atomic_textures` found it, else an empty string."""
    if not getattr(variable, "atomic_texels", False):
        return ""
    return {"int": "@r32i", "uint": "@r32ui"}.get(element_type, "")


def is_texture_fence(converter: Any, statement: Any) -> bool:
    """Whether ``statement`` is ``texture.fence();``."""
    return (
        isinstance(statement, MethodCallNode)
        and statement.method == "fence"
        and not statement.args
        and converter.is_storage_image_expression(statement.object)
    )


def _first_component(converter, argument, vector, is_main):
    value = converter.generate_expression(argument, is_main)
    mapped = str(converter.expression_mapped_type(argument) or "")
    if mapped in {"int", "uint", "uint64"}:
        return value
    if mapped in {"ivec4", "uvec4", "u64vec4"}:
        return f"{converter.generate_postfix_operand(argument, is_main)}.x"
    # Also a scalar converts to the vector that the operation takes.
    return f"{vector}({value}).x"


def render_texture_atomic(
    converter: Any, call: Any, is_main: bool = False, scalar: bool = False
) -> str | None:
    """The CrossGL of the atomic texture operation ``call``, or ``None`` where it is another method.

    ``scalar`` asks for the first component alone, which a statement and a read of ``.x`` need.
    """
    if (
        not isinstance(call, MethodCallNode)
        or call.method not in TEXTURE_ATOMIC_METHODS
        or not converter.is_storage_image_expression(call.object)
    ):
        return None
    method, arguments = call.method, list(call.args)
    image = converter.generate_postfix_operand(call.object, is_main)
    image_type = str(
        converter.resource_classification_type(
            converter.expression_mapped_type(call.object)
        )
    )
    if method in _WIDE and image_type.startswith("u64image"):
        *place, texel = arguments
        coordinate = converter.storage_image_coordinate_expression(call.object, place)
        value = _first_component(converter, texel, "u64vec4", is_main)
        return f"{_WIDE[method]}({image}, {coordinate}, {value})"
    element = {"i": "int", "u": "uint"}.get(image_type[0])
    vector = f"{image_type[0]}vec4"
    store = method == "atomic_store"
    count = 2 if image_type.endswith("Array") else 1
    first = 1 if store else 0
    operands = 0 if method == "atomic_load" else 2 if method == _COMPARE else 1
    if (
        method in _WIDE
        or image_type not in _IMAGES
        or len(arguments) != count + operands
    ):
        return converter.refuse_import(
            f"Metal texture {method} on {image}: CrossGL's image atomics change one 32-bit integer channel of a 1D, 2D, "
            "3D or buffer texture"
        )
    coordinate = converter.storage_image_coordinate_expression(
        call.object, arguments[first : first + count]
    )
    if method == "atomic_load":
        loaded = f"imageLoad({image}, {coordinate})"
        return f"{loaded}.x" if scalar else loaded
    if store:
        value = _first_component(converter, arguments[0], vector, is_main)
        return f"imageStore({image}, {coordinate}, {vector}({value}))"
    if method == _COMPARE:
        expected = converter.generate_metal_atomic_target(arguments[count], is_main)
        desired = _first_component(converter, arguments[count + 1], vector, is_main)
        converter.__dict__.setdefault("required_texel_exchange_types", set()).add(
            image_type
        )
        helper = _exchange_helper(converter, image_type)
        return f"{helper}({image}, {coordinate}, {expected}, {desired})"
    value = _first_component(converter, arguments[count], vector, is_main)
    if method == "atomic_fetch_sub":
        value = f"(0u - {value})" if element == "uint" else f"(-{value})"
    changed = f"{_FETCHES[method]}({image}, {coordinate}, {value})"
    return changed if scalar else f"{vector}({changed}, 0, 0, 1)"


def _exchange_helper(converter, image_type):
    return converter.metal_precise_math_unique_helper_name(
        ("texel_exchange", image_type), f"__crossgl_metal_exchange_{image_type}"
    )


def generate_texture_atomic_support_code(converter: Any, indent: int = 0) -> str:
    """The CrossGL helpers that :func:`render_texture_atomic` called: an exchange that says whether it stored."""
    code = ""
    for image_type in sorted(
        converter.__dict__.get("required_texel_exchange_types") or ()
    ):
        scalar = "int" if image_type[0] == "i" else "uint"
        size = _IMAGES[image_type]
        coordinate = "uint" if size == 1 else f"uvec{size}"
        texel_format = "r32i" if image_type[0] == "i" else "r32ui"
        code += (
            f"@metal_static\nbool {_exchange_helper(converter, image_type)}({image_type} texels @readwrite "
            f"@{texel_format}, {coordinate} at, inout {image_type[0]}vec4 expected, {scalar} desired) {{\n"
            f"    {scalar} old = imageAtomicCompSwap(texels, at, expected.x, desired);\n"
            "    bool stored = old == expected.x;\n"
            "    expected.x = old;\n"
            "    return stored;\n"
            "}\n"
        )
    pad = "    " * indent
    return "".join(pad + line + "\n" for line in code.strip().splitlines())
