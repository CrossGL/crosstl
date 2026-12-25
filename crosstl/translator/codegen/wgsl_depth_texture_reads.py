"""WGSL reads of depth textures without a comparison.

A CrossGL lookup returns four components, and a depth texture gives ``(depth, 0, 0, 1)`` as Vulkan, D3D and Metal
fill the missing ones. WGSL's ``textureSample``, ``textureSampleLevel`` and ``textureLoad`` return the depth of a
``texture_depth_2d`` and its relatives as one ``f32`` (WGSL sections 17.7.4 to 17.7.9), so ``texture(shadow, s, uv).x``
is ``textureSample(shadow, s, uv)`` and every other use builds the vector.

``textureSampleLevel`` takes an integer level of a depth texture. WebGPU samples one only with a non-filtering
sampler, which chooses the nearest level, and so does ``i32(round(level))``. WGSL has no lookup of a depth texture
with a bias or with gradients, so those are refused.
"""

from __future__ import annotations

from .. import ast as A
from ..refusals import WGSLRefusal
from .wgsl_stage_kinds import EXPLICIT_LEVEL_STAGES

__all__ = [
    "wgsl_depth_texture_component",
    "wgsl_depth_texture_read",
    "wgsl_depth_texture_type",
]

_FETCHES = frozenset({"texelfetch", "texelfetchoffset"})
# The operands of each lookup after the texture, the sampler and the coordinate.
_LOOKUPS = {
    "texture": (),
    "texturelod": ("level",),
    "textureoffset": ("offset",),
    "texturelodoffset": ("level", "offset"),
}
_NO_DERIVATIVES = EXPLICIT_LEVEL_STAGES | {"vertex"}
_WITHOUT_FORM = frozenset({"texturegrad", "texturegradoffset"})


def _level(codegen, level):
    value = level.value if isinstance(level, A.LiteralNode) else None
    if isinstance(value, (int, float)) and value == int(value):
        return str(int(value))
    if codegen.scalar_type_name(codegen.expression_type(level)) in {"i32", "u32"}:
        return codegen.generate_expression(level)
    return f"i32(round({codegen.generate_expression_for_target(level, 'float')}))"


def _reads_depth(codegen, args, key) -> bool:
    """Whether the lookup ``key`` with ``args`` reads a depth texture without a comparison."""
    if not args or not codegen.is_depth_texture_type(codegen.expression_type(args[0])):
        return False
    if key in _FETCHES:
        return True
    if (key not in _LOOKUPS and key not in _WITHOUT_FORM) or len(args) < 3:
        return False
    if key == "texture" and len(args) > 3:
        # A biased lookup, which the texture emitter refuses for the texture types without one.
        return False
    sampler = codegen.expression_type(args[1])
    return codegen.is_sampler_type(sampler) and not codegen.is_comparison_sampler_type(
        sampler
    )


def wgsl_depth_texture_type(codegen, call, name):
    """The CrossGL type of ``call`` when it reads or compares a depth texture, or ``None``."""
    key = codegen.semantic_key(name)
    if codegen.is_user_function_name(name):
        return None
    if key.startswith("texturecompare"):
        return "float"
    args = call.arguments
    gathers = key.startswith("texturegather") and codegen.is_depth_texture_type(
        codegen.expression_type(args[0])
    )
    return "vec4<f32>" if gathers or _reads_depth(codegen, args, key) else None


def _depth(codegen, call, name):
    """The ``f32`` expression that ``call``, a lookup named ``name``, reads from a depth texture, or ``None``."""
    key = codegen.semantic_key(name)
    args = list(call.arguments)
    if not _reads_depth(codegen, args, key):
        return None
    if key in _FETCHES:
        fetch = (
            codegen.generate_texel_fetch_call
            if key == "texelfetch"
            else codegen.generate_texel_fetch_offset_call
        )
        return fetch(name, args)
    texture, sampler, coordinate, *rest = args
    text = codegen.generate_expression(texture)
    if key in _WITHOUT_FORM or len(rest) != len(_LOOKUPS[key]):
        raise WGSLRefusal(
            f"WGSL target cannot lower {name}() on the depth texture {text}: WGSL samples a depth texture without a "
            "comparison by textureSample or textureSampleLevel only, with no bias and no gradients"
        )
    operands = dict(zip(_LOOKUPS[key], rest))
    written = [
        text,
        codegen.generate_expression(sampler),
        codegen.sampled_texture_coordinates(texture, coordinate, name),
    ]
    function = "textureSample"
    if "level" in operands or codegen._current_stage_name in _NO_DERIVATIVES:
        function = "textureSampleLevel"
        written.append(
            _level(codegen, operands["level"]) if "level" in operands else "0"
        )
    if "offset" in operands:
        written.append(codegen.generate_expression(operands["offset"]))
    return f"{function}({', '.join(written)})"


def wgsl_depth_texture_read(codegen, call, name):
    """``call``'s four components when it reads a depth texture without a comparison, or ``None``."""
    depth = _depth(codegen, call, name)
    return None if depth is None else f"vec4<f32>({depth}, 0.0, 0.0, 1.0)"


def wgsl_depth_texture_component(codegen, access):
    """The depth alone, for ``access`` to the first component of such a read, or ``None``."""
    call = access.object_expr
    if access.member not in ("x", "r") or not isinstance(call, A.FunctionCallNode):
        return None
    name = getattr(call.function, "name", None)
    if not name or codegen.is_user_function_name(name):
        return None
    return _depth(codegen, call, name)
