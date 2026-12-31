"""Depth comparisons at a chosen level of detail on WGSL output.

``textureSampleCompare`` compares at the level that the change of the coordinate between neighbouring pixels selects,
and ``textureSampleCompareLevel`` at level 0 (WGSL section 17.7). :mod:`..semantics.quad_comparisons` finds the
comparisons with a level, a gradient or a bias, makes sure that the four pixels of a quad run them together, and
stores the position of the pixel in a private variable. The helpers here then give ``textureSampleCompare`` the change
that selects the wanted level.

``crosstl_compare_turn_2d`` is one of four turns. Every pixel of the quad samples around the coordinate of the pixel
whose turn it is, which it computes from its own with ``dpdxFine`` and ``dpdyFine``: moved by ``right`` when the pixel
lies in the other column, and by ``down`` when it lies in the other row. So the coordinate changes by ``right`` and
``down`` over the quad, and the pixel whose turn it is samples exactly where the source does. ``crosstl_compare_quad_2d``
adds the four turns up, each of which is 0 in the other pixels.

The change that selects the level ``L`` is ``exp2(L)`` texels in both directions. On a cube it runs along the two
smaller axes, away from the edge of the face, where a step along the axis ``a`` moves the coordinate in the face by
``a / (2 * major)`` (Vulkan section 16.5.4, "Cube Map Coordinate Transformation"). A level of 0 or less takes
``textureSampleCompareLevel``, whose result does not depend on how exactly the change is measured. A bias multiplies
the coordinate's own change by ``exp2(bias)``.
"""

from __future__ import annotations

from ..semantics.quad_comparisons import COMPARISONS, QUAD_PIXEL, comparison_level

__all__ = ["quad_comparison_call", "wgsl_quad_comparison_helpers"]

_LANE = f"""fn crosstl_quad_lane() -> vec2<f32> {{
    return vec2<f32>(vec2<u32>({QUAD_PIXEL}) & vec2<u32>(1u));
}}"""
_VALUE = """fn crosstl_quad_value_{size}(value: vec{size}<f32>, lane: vec2<f32>, turn: vec2<f32>) -> vec{size}<f32> {{
    let across = select(value, value + (1.0 - 2.0 * lane.x) * dpdxFine(value), lane.x != turn.x);
    return select(across, across + (1.0 - 2.0 * lane.y) * dpdyFine(across), lane.y != turn.y);
}}"""
_TURN = """fn crosstl_compare_turn_{name}({operands}, right: {vector}, down: {vector}, turn: vec2<f32>) -> f32 {{
    let lane = crosstl_quad_lane();
    let other = lane != turn;
    let place = crosstl_quad_value_{size}(coords, lane, turn)
        + select({vector}(0.0), crosstl_quad_value_{size}(right, lane, turn), other.x)
        + select({vector}(0.0), crosstl_quad_value_{size}(down, lane, turn), other.y);
    let compared = textureSampleCompare(source, compare, place, {layer}reference{offset});
    return select(compared, 0.0, any(other));
}}"""
_QUAD = """fn crosstl_compare_quad_{name}({operands}, right: {vector}, down: {vector}) -> f32 {{
    return crosstl_compare_turn_{name}({passed}, right, down, vec2<f32>(0.0, 0.0))
        + crosstl_compare_turn_{name}({passed}, right, down, vec2<f32>(1.0, 0.0))
        + crosstl_compare_turn_{name}({passed}, right, down, vec2<f32>(0.0, 1.0))
        + crosstl_compare_turn_{name}({passed}, right, down, vec2<f32>(1.0, 1.0));
}}"""
_FLAT_STEPS = """    let texels = exp2(clamp(level, 0.0, last)) / vec2<f32>(textureDimensions(source));
    let right = vec2<f32>(texels.x, 0.0);
    let down = vec2<f32>(0.0, texels.y);"""
_CUBE_STEPS = """    let size = abs(coords);
    let major = max(size.x, max(size.y, size.z));
    let texel = 2.0 * major * exp2(clamp(level, 0.0, last)) / f32(textureDimensions(source).x);
    let inward = select(vec3<f32>(texel), vec3<f32>(-texel), coords > vec3<f32>(0.0));
    let on_z = size.z == major;
    let on_x = select(size.x > size.y, false, on_z);
    let right = select(vec3<f32>(inward.x, 0.0, 0.0), vec3<f32>(0.0, inward.y, 0.0), on_x);
    let down = select(vec3<f32>(0.0, 0.0, inward.z), vec3<f32>(0.0, inward.y, 0.0), on_z);"""
_LEVEL = """fn crosstl_compare_level_{name}({operands}, level: f32) -> f32 {{
    let last = f32(textureNumLevels(source) - 1u);
{steps}
    let compared = crosstl_compare_quad_{name}({passed}, right, down);
    let first = textureSampleCompareLevel(source, compare, coords, {layer}reference{offset});
    return select(compared, first, level <= 0.0);
}}"""
_BIAS = """fn crosstl_compare_bias_{name}({operands}, bias: f32) -> f32 {{
    let scale = exp2(bias);
    return crosstl_compare_quad_{name}({passed}, scale * dpdx(coords), scale * dpdy(coords));
}}"""
_KINDS = {"level": [_LEVEL], "bias": [_BIAS], "gradient": []}


def quad_comparison_call(codegen, function_name, arguments):
    """The call of a helper for a comparison at a chosen level, or ``None`` where WGSL has a function for it."""
    if (
        function_name not in COMPARISONS
        or QUAD_PIXEL not in codegen._module_identifier_names
    ):
        return None
    separate = codegen.is_comparison_sampler_type(codegen.expression_type(arguments[1]))
    kind = comparison_level(function_name, arguments, separate)
    if kind is None:
        return None
    codegen.require_depth_texture_operand(arguments[0], function_name)
    texture, sampler, place, reference, *operands = codegen.generate_texture_call_args(
        arguments,
        function_name=function_name,
        implicit=len(arguments) - separate,
        explicit=len(arguments) - separate + 1,
    )
    offset = ""
    if COMPARISONS[function_name][2]:
        offset = operands.pop(0 if kind == "bias" else -1)
    texture_type = codegen.sampled_texture_type(codegen.expression_type(arguments[0]))
    helpers = codegen._quad_comparisons
    key = (texture_type.removeprefix("texture_depth_"), offset)
    kinds = helpers.setdefault(key, set())
    kinds.add(kind)
    helper = "quad" if kind == "gradient" else kind
    values = ", ".join([texture, sampler, place, reference, *operands])
    return f"crosstl_compare_{helper}_{_name(helpers, key)}({values})"


def _name(helpers, key):
    """The end of the names of the helpers for a texture type and an offset, which WGSL wants to be a constant."""
    shape, offset = key
    if not offset:
        return shape
    return f"{shape}_offset{[other for other in helpers if other[1]].index(key)}"


def wgsl_quad_comparison_helpers(codegen):
    """The helpers that the generated comparisons use, in the order in which they call each other."""
    helpers = codegen._quad_comparisons
    if not helpers:
        return ""
    sizes = sorted({3 if key[0].startswith("cube") else 2 for key in helpers})
    texts = [_LANE, *(_VALUE.format(size=size) for size in sizes)]
    for key, kinds in helpers.items():
        shape, offset = key
        size = 3 if shape.startswith("cube") else 2
        layer = "layer, " if shape.endswith("_array") else ""
        names = {
            "name": _name(helpers, key),
            "size": size,
            "vector": f"vec{size}<f32>",
            "operands": (
                f"source: texture_depth_{shape}, compare: sampler_comparison, coords: vec{size}<f32>, "
                f"{'layer: i32, ' if layer else ''}reference: f32"
            ),
            "passed": f"source, compare, coords, {layer}reference",
            "layer": layer,
            "offset": f", {offset}" if offset else "",
            "steps": _CUBE_STEPS if size == 3 else _FLAT_STEPS,
        }
        templates = [_TURN, _QUAD]
        for kind in sorted(kinds):
            templates += _KINDS[kind]
        texts += [template.format(**names) for template in templates]
    return "\n\n".join(texts)
