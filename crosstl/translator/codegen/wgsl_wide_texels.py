"""Texels of 64-bit integers in WGSL output, which naga alone has (``texture_storage_2d<r64uint, atomic>``).

The program holds a 64-bit integer as a ``vec2<u32>`` with the low word first. Two functions turn it into naga's
``u64`` and back beside the texture call, and nothing else of the module needs the type.
"""

__all__ = [
    "is_wide_image",
    "wide_texel_helpers",
    "wide_texel_value",
    "wide_texel_words",
]

_WORDS = "cgl_texel_words"
_VALUE = "cgl_texel_value"
_HELPERS = {
    _WORDS: (
        f"fn {_WORDS}(texel: u64) -> vec2<u32> {{\n"
        "    return vec2<u32>(u32(texel & u64(0xffffffffu)), u32(texel >> 32u));\n"
        "}"
    ),
    _VALUE: (
        f"fn {_VALUE}(words: vec2<u32>) -> u64 {{\n"
        "    return u64(words.x) | (u64(words.y) << 32u);\n"
        "}"
    ),
}


def is_wide_image(codegen, image):
    """Whether ``image`` is a storage texture of 64-bit integers."""
    name = codegen.resource_type_name(codegen.expression_type(image)) or ""
    return name.startswith("u64image")


def wide_texel_words(codegen, load):
    """The words of the texel that the rendered ``load`` returns."""
    codegen._wide_texel_helpers.add(_WORDS)
    return f"{_WORDS}({load}.x)"


def wide_texel_value(codegen, words):
    """The ``u64`` of the rendered ``words``."""
    codegen._wide_texel_helpers.add(_VALUE)
    return f"{_VALUE}({words})"


def wide_texel_helpers(codegen):
    """The functions that the generated calls use."""
    return "\n\n".join(_HELPERS[name] for name in sorted(codegen._wide_texel_helpers))
