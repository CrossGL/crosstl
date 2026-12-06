"""Storage blocks whose element type holds an opaque type.

A GLSL interface block declares its members as variables outside a block are declared, except that "opaque types
are not allowed" (GLSL 4.60 and GLSL ES 3.20, section 4.3.9 "Interface Blocks"); a structure that holds a sampler,
texture, image or atomic counter can only be a uniform outside every block. A CrossGL buffer of such structures, as a
Metal argument buffer (``device const Slot* slots`` with ``struct Slot { texture2d<float> tex; }``) imports, has no
GLSL declaration, and glslang rejects the block GLSL output wrote for it ("member of block cannot be or contain a
sampler, image, or atomic_uint type").

:func:`opaque_block_member` finds the first opaque member of a block's element type, through nested structures and
arrays, so that the generator refuses the buffer with a typed diagnostic instead. A uniform block is refused the same
way: Metal ``constant Slot& slot`` imports as a CrossGL uniform of the structure, which GLSL writes as a block.
"""

from __future__ import annotations

import re

from .array_utils import split_array_type_suffix

__all__ = ["opaque_block_member", "opaque_block_member_reason"]

# The opaque types of GLSL 4.60 section 4.1.7 and of GL_KHR_vulkan_glsl (separate textures and samplers, subpass
# inputs) and GL_EXT_ray_query / GL_EXT_ray_tracing (acceleration structures, ray queries).
_OPAQUE_TYPE = re.compile(
    r"(?:[iu]?(?:sampler|texture|image)\w*|sampler|samplerShadow|atomic_uint|"
    r"[iu]?subpassInput(?:MS)?|accelerationStructure(?:EXT|NV)|rayQueryEXT)"
)


def _is_opaque(generator, type_name):
    if _OPAQUE_TYPE.fullmatch(type_name):
        return True
    mapped = generator.map_type(type_name)
    return isinstance(mapped, str) and bool(_OPAQUE_TYPE.fullmatch(mapped.strip()))


def opaque_block_member(generator, element_type, seen=None):
    """The opaque type and the member path of ``element_type`` that holds it, or None.

    ``element_type`` is a block member's type name, possibly with array extents; structures are looked up in
    ``generator.struct_member_types``.
    """
    base, _extents = split_array_type_suffix(str(element_type or "").strip())
    base = base.strip()
    if not base:
        return None
    members = generator.struct_member_types.get(base)
    if members is None:
        return (base, ()) if _is_opaque(generator, base) else None
    seen = set() if seen is None else seen
    if base in seen:
        return None
    seen.add(base)
    for member_name, member_type in members.items():
        found = opaque_block_member(generator, member_type, seen)
        if found is not None:
            opaque, path = found
            return opaque, (member_name, *path)
    return None


def opaque_block_member_reason(generator, block_kind, name, element_type):
    """The refusal reason for block ``name`` of ``element_type``, or None when no member is opaque."""
    found = opaque_block_member(generator, element_type)
    if found is None:
        return None
    opaque, path = found
    where = f"member '{'.'.join(path)}' of " if path else ""
    return (
        f"{block_kind} '{name}': {where}its element type '{element_type}' is the opaque type "
        f"'{opaque}', which a GLSL interface block cannot hold (GLSL 4.60 section 4.3.9); declare the "
        "resources as separate textures and samplers (or arrays of them) instead of structure members"
    )
