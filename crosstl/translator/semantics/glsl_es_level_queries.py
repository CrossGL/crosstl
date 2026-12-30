"""The level of detail a lookup would use, for GLSL ES and WebGL 2, which have no ``textureQueryLod``.

``textureQueryLod(t, P).y`` is the level the derivatives of the coordinates give, relative to the base level and
before it is limited to the levels the texture has (GLSL 4.60 section 8.9.1): HLSL's
``CalculateLevelOfDetailUnclamped`` and MSL's ``calculate_unclamped_lod``. OpenGL ES computes it the same way
(OpenGL ES 3.2 section 8.14.1), so :func:`lower_es_level_queries` writes that computation:

.. code-block:: glsl

    float cgl_query_level(vec2 place, vec2 size) {
        vec2 across = dFdx(place) * size;
        vec2 down = dFdy(place) * size;
        return 0.5 * log2(max(max(dot(across, across), dot(down, down)), 1e-36));
    }

The coordinate of a cube map is a direction, whose derivatives are first carried to the face it points at. An OpenGL
ES texture has no level-of-detail bias of its own, so there is none to add. Without derivatives the level would be
minus infinity, which GLSL ES leaves undefined, and the lower limit gives about -60 instead.

``textureQueryLod(t, P).x``, the level after that limit, needs the number of levels of the texture, which no GLSL ES
version can ask for, so the generator still refuses it.

An HLSL GetDimensions call can also write the mip count, even where the caller needs only the dimensions.
An unobserved write to a plain local needs no query. A read of the count still needs textureQueryLevels,
which neither WebGL 2 nor GLSL ES has.
"""

from __future__ import annotations

import functools
from collections import Counter

from .. import ast as A
from .declared_types import _nodes
from .helpers import HELPER_MARK
from .hub_types import call_name
from .rewrite import child_slot_list, clone, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["cube_texel_derivatives", "lower_es_level_queries"]

_MARK = "glsl_es_level_queries"
_NAME = "cgl_query_level"
_QUERY = "textureQueryLod"
_LEVEL_COUNT = "textureQueryLevels"
# Shape of a texture -> the coordinates that select a texel of a layer; a cube map's are a direction.
_LANES = {"1D": 2, "1DArray": 2, "2D": 2, "2DArray": 2, "3D": 3}
_CUBES = frozenset({"Cube", "CubeArray"})

_LEVEL = "return 0.5 * log2(max(max(dot(across, across), dot(down, down)), 1e-36));\n}"


def _plain_source(name, lanes):
    vector = f"vec{lanes}"
    return (
        f"float {name}({vector} place, {vector} size) {{\n"
        f"{vector} across = dFdx(place) * size;\n"
        f"{vector} down = dFdy(place) * size;\n{_LEVEL}"
    )


def cube_texel_derivatives(right, below):
    """Statements that carry the derivatives of the direction ``place`` to the face it points at.

    They declare ``across`` and ``down``, in texels of a face ``size`` texels wide.
    """

    # On the face of the largest coordinate m, the others are divided by m and span two units for size texels.
    def carried(derivative):
        return f"({derivative}.xy * axis.z - axis.xy * {derivative}.z) * (0.5 * size / (axis.z * axis.z))"

    return (
        "vec3 axis = place;\n"
        f"vec3 rightward = {right};\n"
        f"vec3 downward = {below};\n"
        "vec3 extent = abs(place);\n"
        "if (extent.x >= extent.y && extent.x >= extent.z) {\n"
        "axis = axis.yzx;\nrightward = rightward.yzx;\ndownward = downward.yzx;\n"
        "} else if (extent.y >= extent.z) {\n"
        "axis = axis.xzy;\nrightward = rightward.xzy;\ndownward = downward.xzy;\n}\n"
        f"vec2 across = {carried('rightward')};\n"
        f"vec2 down = {carried('downward')};\n"
    )


def _cube_source(name):
    return (
        f"float {name}(vec3 place, float size) {{\n"
        f"{cube_texel_derivatives('dFdx(place)', 'dFdy(place)')}{_LEVEL}"
    )


@functools.lru_cache(maxsize=None)
def _parsed(source):
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    text = "shader __cgl_level_queries {\n" + source + "\n}\n"
    (function,) = SOURCE_REGISTRY.get("cgl").parse(text).functions
    return function


def _shape(type_name):
    """The shape a sampled texture type names, such as ``2DArray`` for ``isampler2DArrayShadow``."""
    plain = type_name[1:] if type_name[:1] in ("i", "u") else type_name
    for prefix in ("sampler", "texture"):
        if plain.startswith(prefix):
            return plain[len(prefix) :].removesuffix("Shadow")
    return None


def _level_count_store(statement, scope):
    if (
        not isinstance(statement, A.ExpressionStatementNode)
        or statement.attributes
        or statement.is_tail_expression
    ):
        return None
    write = statement.expression
    if (
        not isinstance(write, A.AssignmentNode)
        or write.operator != "="
        or not isinstance(write.target, A.IdentifierNode)
    ):
        return None
    call = write.value
    if (
        isinstance(call, A.FunctionCallNode)
        and isinstance(call.function, A.IdentifierNode)
        and not call.generic_suffix_present
        and call_name(call) == "uint"
        and "uint" not in scope.functions
        and len(call.arguments) == 1
    ):
        call = call.arguments[0]
    if (
        not isinstance(call, A.FunctionCallNode)
        or not isinstance(call.function, A.IdentifierNode)
        or call.generic_suffix_present
        or call_name(call) != _LEVEL_COUNT
        or len(call.arguments) != 1
        or not isinstance(call.arguments[0], A.IdentifierNode)
    ):
        return None
    resource = scope.node_type(call.arguments[0])
    shape = _shape(str(getattr(resource, "name", "") or ""))
    if shape in _LANES or shape in _CUBES:
        return write.target.name
    return None


def _omit_unused_counts(block, scope):
    """Drop only simple local writes of a pure count. Keep all aliased and observable destinations."""
    declarations = {}
    candidates = {}
    for statement in block.statements:
        if isinstance(statement, A.VariableNode):
            if (
                isinstance(statement.var_type, A.PrimitiveType)
                and statement.var_type.name in ("int", "uint")
                and statement.initial_value is None
                and statement.is_mutable
                and not statement.is_type_alias
                and not statement.attributes
                and not statement.qualifiers
                and not statement.resource_qualifiers
            ):
                declarations[statement.name] = statement
            else:
                declarations.pop(statement.name, None)
        elif (name := _level_count_store(statement, scope)) in declarations:
            candidates[name] = (declarations[name], statement)
    if not candidates:
        return
    # Count whole statements separately even if a caller reused an identifier
    # node. A read, second store, address taken or use in a helper disqualifies it.
    refs = Counter(
        node.name
        for statement in block.statements
        for node in _nodes(statement)
        if isinstance(node, A.IdentifierNode)
    )
    dropped = {
        id(statement)
        for name, pair in candidates.items()
        if refs[name] == 1
        for statement in pair
    }
    if dropped:
        block.statements = [s for s in block.statements if id(s) not in dropped]


class _LevelQueries(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.taken = {str(getattr(node, "name", None)) for node in _nodes(program)}
        self.names = {}
        self.sources = []
        self.has_counts = (
            _LEVEL_COUNT in self.taken and _LEVEL_COUNT not in self.scope.functions
        )

    def visit(self, node):
        if self.has_counts and isinstance(node, A.BlockNode):
            _omit_unused_counts(node, self.scope)
        for field, key in child_slot_list(node):
            level = self._level(get_child(node, field, key))
            if level is not None:
                set_child(node, field, key, level)

    visit_declaration = visit

    def _level(self, node):
        """The computation of the unlimited level that ``node`` reads, or ``None`` when it reads none."""
        if isinstance(node, A.MemberAccessNode):
            query, member = node.object_expr, node.member
        elif isinstance(node, A.SwizzleNode):
            query, member = node.vector_expr, node.components
        else:
            return None
        if (
            str(member) not in ("y", "g", "t")
            or not isinstance(query, A.FunctionCallNode)
            or call_name(query) != _QUERY
            or _QUERY in self.scope.functions
        ):
            return None
        arguments = list(query.arguments or [])
        if len(arguments) not in (2, 3):
            return None
        texture, place = arguments[0], arguments[-1]
        declared = getattr(self.scope.node_type(texture), "name", None)
        shape = _shape(str(declared or ""))
        lanes = 3 if shape in _CUBES else _LANES.get(shape)
        if lanes is None:
            return None
        coordinates = self.scope.infer(place)
        if coordinates is None or coordinates.lanes < lanes:
            return None
        if coordinates.lanes > lanes:
            place = A.MemberAccessNode(place, "xyz"[:lanes])
        size = A.FunctionCallNode(
            A.IdentifierNode("textureSize"),
            [clone(texture), A.LiteralNode(0, A.PrimitiveType("int"))],
        )
        if shape in _CUBES:
            size = A.FunctionCallNode(
                A.IdentifierNode("float"), [A.MemberAccessNode(size, "x")]
            )
        else:
            if shape.endswith("Array"):
                size = A.MemberAccessNode(size, "xy")
            size = A.FunctionCallNode(A.IdentifierNode(f"vec{lanes}"), [size])
        return A.FunctionCallNode(
            A.IdentifierNode(self._helper(shape in _CUBES, lanes)),
            [place, size],
            source_location=getattr(node, "source_location", None),
        )

    def _helper(self, cube, lanes):
        key = "cube" if cube else lanes
        if key not in self.names:
            base = name = _NAME + {"cube": "_cube", 3: "_3d"}.get(key, "")
            count = 1
            while name in self.taken:
                count += 1
                name = f"{base}_{count}"
            self.taken.add(name)
            self.names[key] = name
            self.sources.append(
                _cube_source(name) if cube else _plain_source(name, lanes)
            )
        return self.names[key]


def lower_es_level_queries(program) -> None:
    """Compute the level of detail that ``program`` asks for before it is limited, for GLSL ES and WebGL."""
    if not isinstance(program, A.ShaderNode):
        return
    if not isinstance(getattr(program, "functions", None), list):
        return
    queries = _LevelQueries(program)
    queries.run_program()
    helpers = []
    for source in queries.sources:
        function = clone(_parsed(source))
        function.annotations[HELPER_MARK] = _MARK
        helpers.append(function)
    program.functions[0:0] = helpers
