"""Structures whose name is a vector or matrix type of the target's own library, renamed.

``struct Vec3 { float x, y, z; };`` is an ordinary structure in C++, Rust and Mojo programs. The Rust generator writes
its vectors with glam's names, ``Vec3`` and ``UVec3``, and the WGSL generator reads the names of built-in types without
regard to their case, so there the structure and the vector became one type: the program did not compile, or a buffer
of the structure had the layout of a vector. The SPIR-V generator reads those of textures and samplers so, those of HLSL and GLSL the ones of small
integers. The structure takes underscores until its name is free (``Vec3_``).

Generic structures keep their name, since both generators read ``Vec3<f32>`` as a vector on purpose.
"""

from __future__ import annotations

import functools
import re

from ..ast import ShaderNode
from .builtin_type_names import BUILTIN_TYPE_NAMES
from .declared_types import _nodes
from .hub_types import iter_structs

__all__ = ["rename_library_type_names"]

_GLAM_TYPES = frozenset(
    {
        *(
            f"{scalar}Vec{count}"
            for scalar in ("", "D", "I", "U", "B", "I16", "U16", "I64", "U64")
            for count in (2, 3, 4)
        ),
        *(f"{scalar}Mat{count}" for scalar in ("", "D") for count in (2, 3, 4)),
        *(f"Mat{c}x{r}" for c in (2, 3, 4) for r in (2, 3, 4) if c != r),
        "Vec3A",
        "Mat3A",
        "BVec3A",
        "BVec4A",
    }
)
_MOJO_TYPES = frozenset({"Bool", "Int", "UInt"})
_SMALL_INTEGERS = {
    "directx": frozenset({"char", "uchar"}),
    "opengl": frozenset({"char", "uchar", "short", "ushort"}),
}
_RESOURCE = re.compile(r"(?:texture|sampler|image)(?:1d|2d|3d|cube)(?:ms)?(?:array)?")


@functools.cache
def _caseless_names():
    return frozenset(name.lower() for name in BUILTIN_TYPE_NAMES)


def _is_taken(name, target):
    if target == "rust":
        return name in _GLAM_TYPES
    if target == "vulkan":
        return _RESOURCE.fullmatch(name.lower()) is not None
    if target in _SMALL_INTEGERS:
        return name != name.lower() and name.lower() in _SMALL_INTEGERS[target]
    if name in _MOJO_TYPES:
        return True
    return name not in BUILTIN_TYPE_NAMES and name.lower() in _caseless_names()


def rename_library_type_names(program, target) -> None:
    """Rename the structures of ``program`` that ``target``'s generator would take for a type of its own."""
    if target not in {"rust", "vulkan", "wgsl", *_SMALL_INTEGERS} or not isinstance(
        program, ShaderNode
    ):
        return
    clashing = {
        struct.name
        for struct in iter_structs(program)
        if isinstance(struct.name, str)
        and not getattr(struct, "generic_params", None)
        and _is_taken(struct.name, target)
    }
    if not clashing:
        return
    nodes = list(_nodes(program))
    used = {
        name for node in nodes if isinstance(name := getattr(node, "name", None), str)
    }
    renames = {}
    for name in sorted(clashing):
        free = f"{name}_"
        while free in used:
            free += "_"
        used.add(free)
        renames[name] = free
    for node in nodes:
        name = getattr(node, "name", None)
        if isinstance(name, str) and name in renames:
            node.name = renames[name]
