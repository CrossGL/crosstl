"""The image types that ``spirv_std::image`` names, such as ``Image2d`` for ``Image!(2D, type=f32, sampled)``.

A program that uses one gets the alias of the crate (``spirv-std/src/image.rs``) as if it declared it.
"""

from __future__ import annotations

__all__ = ["add_image_aliases"]

_SAMPLED = {"": "f32", "U": "u32", "I": "i32"}
_ALIASES = {
    **{
        f"Image{dimension}d{letter}{array}": (
            f"{dimension}D, type={scalar}, sampled" + (", arrayed" if array else "")
        )
        for dimension in "123"
        for letter, scalar in _SAMPLED.items()
        for array in ("", "Array")
    },
    **{
        f"StorageImage{dimension}d{letter}": (
            f"{dimension}D, type={scalar}, sampled=false"
        )
        for dimension in "123"
        for letter, scalar in _SAMPLED.items()
    },
    "Cubemap": "cube, type=f32, sampled",
}


def add_image_aliases(program, words, parse):
    """Declare the aliases among ``words``, the names in ``program``, that it does not declare itself."""
    if "spirv_std" not in words:
        return
    declared = {
        str(getattr(item, "name", ""))
        for items in (program.structs, program.enums, program.type_aliases)
        for item in items or []
    }
    names = [name for name in _ALIASES if name in words and name not in declared]
    if names:
        source = "\n".join(f"type {name} = Image!({_ALIASES[name]});" for name in names)
        program.type_aliases[:0] = parse(source).type_aliases
