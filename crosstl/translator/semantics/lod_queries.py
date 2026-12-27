"""The level of detail an implicit sample would use, for WGSL, which has no function for it.

``textureQueryLod(t, s, P)`` returns the mipmap levels that a sample would read and the level of detail it would compute
(GLSL 4.60 section 8.9.1). WGSL samples with the same derivatives but does not tell the result, so
:func:`write_lod_queries` computes it as the Vulkan specification defines it (section 16.5.7, "Scale Factor, Level-of-
Detail Operation and Image Level(s) Selection"): the base-two logarithm of the longer of the two derivatives of the texel
coordinate. For a cube map that is the coordinate on the face that ``P`` points at. The first component is limited to
the levels the texture has.

A shader cannot read the limits, the bias and the anisotropy of its sampler, so they are not part of the result.
"""

from __future__ import annotations

from .. import ast as A
from .helpers import HELPER_MARK
from .hub_types import call_name
from .rewrite import call, child_slot_list, clone, get_child, set_child
from .scoped_walk import ScopedWalker
from .webgl_sampler_arrays import parsed_function

__all__ = ["write_lod_queries"]

_QUERY = "textureQueryLod"
_PREFIX = "cgl_query_lod_"
_RESULT = """
    float level = 0.5 * log2(max(max(dot(across, across), dot(down, down)), 1.0e-30));
    return vec2(clamp(level, 0.0, float(levels - 1)), level);"""
_PLANE = """vec2 {name}({kind} place, {kind} size, int levels) {{
    {kind} across = dFdx(place) * size;
    {kind} down = dFdy(place) * size;"""
# The derivatives of a quotient: the coordinate on a face is half of the two shorter components over the longest one.
_CUBE = """vec2 {name}(vec3 place, vec2 size, int levels) {{
    vec3 right = dFdx(place);
    vec3 below = dFdy(place);
    vec3 reach = abs(place);
    vec3 face = place;
    if (reach.x > reach.y && reach.x > reach.z) {{
        face = place.yzx;
        right = right.yzx;
        below = below.yzx;
    }} else if (reach.y > reach.z) {{
        face = place.zxy;
        right = right.zxy;
        below = below.zxy;
    }}
    vec2 scale = size * 0.5 / (face.z * face.z);
    vec2 across = (right.xy * face.z - face.xy * right.z) * scale;
    vec2 down = (below.xy * face.z - face.xy * below.z) * scale;"""


def _shape(type_name):
    """``1d``, ``2d``, ``3d`` or ``cube``, from the name of a texture type."""
    name = type_name.lower()
    return next((shape for shape in ("cube", "1d", "3d", "2d") if shape in name), None)


class _Queries(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.shapes = set()

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.FunctionCallNode) and call_name(child) == _QUERY:
                replacement = self.computed(child)
                if replacement is not None:
                    set_child(node, field, key, replacement)

    def computed(self, node):
        texture, place = node.arguments[0], node.arguments[-1]
        declared = self.scope.node_type(texture)
        shape = _shape(str(getattr(declared, "name", "") or ""))
        if shape is None:
            return None
        size = call(
            "textureSize", [clone(texture), A.LiteralNode(0, A.PrimitiveType("int"))]
        )
        layered = "array" in declared.name.lower()
        kind = {"1d": "float", "3d": "vec3"}.get(shape, "vec2")
        if layered:
            size = A.MemberAccessNode(size, "x" if shape == "1d" else "xy")
        lanes = {"1d": 1, "2d": 2}.get(shape, 3)
        given = self.scope.infer(place)
        if given is None or given.lanes < lanes:
            return None
        if given.lanes > lanes:
            # HLSL's coordinate of a layered texture holds the layer as well.
            place = A.MemberAccessNode(place, "xyz"[:lanes])
        self.shapes.add(shape)
        return call(
            f"{_PREFIX}{shape}",
            [place, call(kind, [size]), call("textureQueryLevels", [clone(texture)])],
        )


def write_lod_queries(program, target) -> None:
    """Compute the level-of-detail queries of ``program`` for WGSL."""
    if str(target or "").lower() != "wgsl" or not isinstance(program, A.ShaderNode):
        return
    if not isinstance(getattr(program, "functions", None), list):
        return
    queries = _Queries(program)
    queries.run_program()
    for shape in sorted(queries.shapes):
        kind = {"1d": "float", "3d": "vec3"}.get(shape, "vec2")
        head = _CUBE if shape == "cube" else _PLANE
        source = head.format(name=f"{_PREFIX}{shape}", kind=kind) + _RESULT + "\n}"
        if shape == "1d":
            source = source.replace(
                "max(dot(across, across), dot(down, down))",
                "max(across * across, down * down)",
            )
        function = clone(parsed_function(source))
        function.annotations[HELPER_MARK] = "lod_queries"
        program.functions.insert(0, function)
