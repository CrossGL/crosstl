"""Storage-image atomics in WGSL output, which has them as statements only.

CrossGL performs an atomic read-modify-write on a storage-image texel with ``imageAtomicAdd``, ``imageAtomicMin``,
``imageAtomicMax``, ``imageAtomicAnd``, ``imageAtomicOr``, ``imageAtomicXor``, ``imageAtomicExchange`` and
``imageAtomicCompSwap``, as GLSL does (GLSL 4.60 section 8.12). WGSL has no atomic texture built-in: its texture
built-ins (WGSL section 17.7) read, write and query storage textures, and its atomic built-ins (section 17.8) take
a pointer to an ``atomic<T>`` in the ``storage`` or ``workgroup`` address space, which a texel is not.

naga adds ``textureAtomicAdd`` and its relatives, which return nothing, on textures with the access ``atomic``, for
devices with wgpu's ``TEXTURE_ATOMIC`` feature. :func:`wgsl_image_atomic_statement` writes them where the program drops
the result. A store cannot implement an exchange, even if the old value is unused. Every other use is refused with
:class:`WGSLImageAtomicUnsupportedError`.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..semantics.hub_types import call_name
from .wgsl_wide_texels import is_wide_image, wide_texel_value

__all__ = [
    "WGSLImageAtomicUnsupportedError",
    "is_image_atomic_name",
    "wgsl_image_atomic_statement",
]

_STATEMENTS = {
    f"imageAtomic{operation}": f"textureAtomic{operation}"
    for operation in ("Add", "And", "Max", "Min", "Or", "Xor")
}


class WGSLImageAtomicUnsupportedError(TranslationDiagnostic):
    """An atomic operation on a storage-image texel, which no WGSL built-in performs."""

    def __init__(self, function_name, image):
        self.function_name = function_name
        self.image = image
        self.missing_capabilities = ("wgsl.storage-texture-atomics",)
        if function_name == "imageAtomicExchange":
            reason = "naga has no atomic exchange on a storage texture and a texture store is non-atomic"
        elif function_name == "imageAtomicCompSwap":
            reason = "naga has no atomic compare-exchange on a storage texture"
        else:
            reason = "naga has no atomic storage-texture operation that returns the old value"
        super().__init__(
            f"WGSL target cannot lower {function_name}() on {image}: {reason}. "
            "Keep the values in a storage buffer of atomic<u32> or atomic<i32> instead",
            target="wgsl",
            code=f"{CODE_PREFIX}wgsl-image-atomic-unsupported",
        )


def is_image_atomic_name(normalized_name) -> bool:
    """Whether ``normalized_name``, a lower-case call name, is one of CrossGL's storage-image atomics."""
    return isinstance(normalized_name, str) and normalized_name.startswith(
        "imageatomic"
    )


def wgsl_image_atomic_statement(codegen, node):
    """The call that changes a texel for the image atomic ``node``, whose result is dropped, or ``None``."""
    if not isinstance(node, A.FunctionCallNode):
        return None
    name = call_name(node)
    if name not in _STATEMENTS or len(node.arguments) != 3:
        return None
    if codegen.is_user_function_name(name):
        return None
    image, coordinate, value = node.arguments
    codegen.require_writable_storage_texture_resource(image, name)
    element = codegen.storage_image_element(image)
    place = ", ".join(codegen.storage_texture_coordinate_args(image, coordinate))
    wide = is_wide_image(codegen, image)
    texel = f"{element}({codegen.generate_expression(value)})"
    if wide:
        texel = wide_texel_value(codegen, codegen.generate_expression(value))
    function = _STATEMENTS[name]
    return f"{function}({codegen.generate_expression(image)}, {place}, {texel})"
