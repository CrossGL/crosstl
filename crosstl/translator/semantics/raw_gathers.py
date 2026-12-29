"""``GatherRaw`` of HLSL for the targets that have only plain gathers.

Shader Model 6.7's ``t.GatherRaw(s, uv)`` returns the bits of the four texels of a texture declared with one unsigned
component (``Texture2D<uint>``), whatever the format of the resource is. The importer keeps the call and the declared
type, which HLSL output writes back. For every other target :func:`write_raw_gathers` writes the gather of the first
component of an unsigned texture, which returns the same four values: the host gives those targets a view whose format
holds the bits as unsigned integers, because the format of a view is what their textures are read with.

A texture of 64-bit texels has no such view, so :class:`TargetRefusal` names it.
"""

from __future__ import annotations

from .. import ast as A
from ..refusals import TargetRefusal
from .rewrite import call, child_slot_list, get_child, set_child

__all__ = ["RAW_GATHERS", "write_raw_gathers"]

_RAW_GATHER = "GatherRaw"
RAW_GATHERS = frozenset({_RAW_GATHER})
_TEXTURES = {
    "Texture2D": "utexture2D",
    "Texture2DArray": "utexture2DArray",
    "TextureCube": "utextureCube",
    "TextureCubeArray": "utextureCubeArray",
}
# The element types whose values a gather of 32-bit integers holds, with the constructor that narrows the result.
_ELEMENTS = {
    "uint": None,
    "uint32_t": None,
    "u32": None,
    "uint16": "u16vec4",
    "uint16_t": "u16vec4",
    "u16": "u16vec4",
}
_NATIVE_TARGETS = frozenset({"directx", "hlsl", "cgl", "crossgl"})


def _is_raw_gather(node):
    return (
        isinstance(node, A.FunctionCallNode)
        and isinstance(node.function, A.MemberAccessNode)
        and node.function.member == _RAW_GATHER
    )


class _RawGathers:
    def __init__(self, target):
        self.target = target
        # Name of a texture variable: the constructor its gathers need, or ``None``.
        self.narrowed = {}

    def declare(self, program):
        """Give every texture with one unsigned component CrossGL's own type for it."""
        for node in program.walk():
            for field in ("var_type", "param_type", "member_type"):
                declared = getattr(node, field, None)
                while isinstance(declared, A.ArrayType):
                    declared = declared.element_type
                if (
                    isinstance(declared, A.NamedType)
                    and declared.name in _TEXTURES
                    and len(declared.generic_args) == 1
                ):
                    element = str(getattr(declared.generic_args[0], "name", ""))
                    if element in _ELEMENTS:
                        self.narrowed[node.name] = _ELEMENTS[element]
                        declared.name = _TEXTURES[declared.name]
                        declared.generic_args = []

    def rewrite(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.ASTNode):
                continue
            self.rewrite(child)
            if _is_raw_gather(child):
                set_child(node, field, key, self.gather(child))

    def gather(self, node):
        texture = node.function.object
        root = texture
        while isinstance(root, A.ArrayAccessNode):
            root = root.array
        name = getattr(root, "member", None) or getattr(root, "name", "")
        operands = list(node.arguments)
        if name not in self.narrowed or len(operands) not in (2, 3):
            raise TargetRefusal(
                f"{_RAW_GATHER} of '{name}' has no counterpart in {self.target}: only textures with one unsigned "
                "component of 16 or 32 bits do",
                target=self.target,
            )
        function = "textureGather" if len(operands) == 2 else "textureGatherOffset"
        value = call(function, [texture, *operands])
        constructor = self.narrowed[name]
        return value if constructor is None else call(constructor, [value])


def write_raw_gathers(program, target) -> None:
    """Write every ``GatherRaw`` of ``program`` as a plain gather, unless ``target`` is HLSL."""
    target = str(target or "").lower()
    if target in _NATIVE_TARGETS or not isinstance(program, A.ShaderNode):
        return
    if any(_is_raw_gather(node) for node in program.walk()):
        gathers = _RawGathers(target)
        gathers.declare(program)
        gathers.rewrite(program)
