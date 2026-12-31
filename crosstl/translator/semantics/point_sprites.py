"""Point sprites for Direct3D, which draws each point as one pixel.

GLSL, Metal and SPIR-V draw a point as a square of ``gl_PointSize`` pixels, and ``gl_PointCoord`` is the place of the
pixel inside of it. Direct3D 10 and later have neither: Microsoft's guide replaces them with a geometry shader that
turns each point into two triangles, and ANGLE does so for WebGL. :func:`draw_point_sprites` adds that stage for a
fragment shader that reads ``gl_PointCoord``::

    geometry {
        @ maxvertexcount(4)
        void expand_points(point PointSpriteInput center[1], inout TriangleStream<PointSpriteOutput> sprite) { ... }
    }

It takes the position, ``gl_PointSize`` (``PSIZE``) and what the fragment shader reads from the vertex shader, and hands
the fragment shader the place in the square as a varying. The size is in pixels and the position in clip space, so the
stage needs the size of the viewport, which the host stores in the constant buffer ``PointSpriteViewport``. The host adds
the stage to the pipeline that draws points.

The leading ``// crosstl-point-sprites:`` line of the output names the stage and the constant buffer. A program that
already has a stage between the two stays refused.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_values import glsl_builtin_name
from .hub_types import FLOAT32, type_from_node
from .rewrite import clone
from .stage_varyings import (
    FreshNames,
    allocate_locations,
    explicit_location,
    int_literal,
    location_span,
    member_type,
    semantic,
    semantic_location,
    stage_name,
    stages,
    type_name,
)
from .vulkan_hlsl import VULKAN_HLSL

__all__ = ["POINT_SPRITES", "VIEWPORT", "draw_point_sprites"]

_HLSL_TARGETS = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
# The annotation of a program that has the stage, and of the stage's entry point: which fragment shader it is for.
POINT_SPRITES = "point_sprites"
VIEWPORT = "PointSpriteViewport"
_PLACE = "POINTCOORD"
# What the vertex shader may write beside the position and the size, which the new stage passes on.
_PASSED = frozenset(
    {"gl_Layer", "gl_ViewportIndex", "gl_ClipDistance", "gl_CullDistance"}
)
# The attributes of a parameter that the host binds, and of a colour that the frame buffer holds.
_BOUND = frozenset(
    "binding buffer color group register sampler set space texture vk_binding".split()
)
_DIRECTIONS = frozenset({"input", "output"})
# The members of the new stage's own structures.
_OWN = {
    "gl_Position": "position",
    "gl_FragCoord": "position",
    "gl_PointSize": "size",
    "gl_PointCoord": "place",
    "gl_PrimitiveID": "primitive",
}
_BETWEEN = frozenset(
    {"geometry", "mesh", "task", "tessellation_control", "tessellation_evaluation"}
)
_STAGE = """
shader sprites {{
    struct {input} {{ vec4 position @gl_Position; {size} }};
    struct {output} {{ vec2 place @{place}; vec4 position @gl_Position; {size_out} {primitive_out} }};
    geometry {{
        @ maxvertexcount(4)
        void {entry}(point {input} center[1], inout TriangleStream<{output}> sprite{primitive_in}) @ stage_entry {{
            vec2 extent = {width} / {viewport} * center[0].position.w;
            for (uint corner = 0u; corner < 4u; corner++) {{
                {output} next;
                next.place = vec2(corner % 2u == 0u ? 0.0 : 1.0, corner < 2u ? 0.0 : 1.0);
                next.position = center[0].position;
                next.position.x += (next.place.x * 2.0 - 1.0) * extent.x;
                next.position.y += (1.0 - next.place.y * 2.0) * extent.y;
                {size_copy}
                {primitive_copy}
                sprite.Append(next);
            }}
        }}
    }}
}}
"""


def draw_point_sprites(program, target) -> int:
    """Give each fragment shader of ``program`` that reads ``gl_PointCoord`` a stage that expands points; how many."""
    if str(target or "").lower() not in _HLSL_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    if (program.annotations or {}).get(VULKAN_HLSL):
        return 0
    found = stages(program)
    if any(stage_name(stage) in _BETWEEN for stage in found):
        return 0
    fragments = [stage for stage in found if stage_name(stage) == "fragment"]
    drawn = 0
    for index, stage in enumerate(fragments):
        drawn += _expand(program, stage, found, index, drawn)
    if drawn:
        program.annotations[POINT_SPRITES] = drawn
    return drawn


def _expand(program, stage, found, index, number):
    entry = getattr(stage, "entry_point", None)
    structs = _structs(program, stage)
    declared = [
        *(getattr(entry, "parameters", None) or []),
        *_variables(stage, "input"),
    ]
    inputs = _members(declared, structs)
    if inputs is None:
        return False
    places = [node for node in inputs if _is(node, "gl_PointCoord")]
    if len(places) != 1 or type_from_node(_type(places[0])) != FLOAT32.with_lanes(2):
        return False
    if "out" in (getattr(places[0], "qualifiers", None) or []):
        return False
    varyings = [node for node in inputs if _is_varying(node) and node is not places[0]]
    written = _written(program, found, varyings)
    if written is None:
        return False
    if written:
        given = [node for node in written[0] if _is(node, *_PASSED)]
        sized = any(_is(node, "gl_PointSize") for node in written[0])
    else:
        given, sized = [node for node in inputs if _is(node, *_PASSED)], True
    _state_locations(varyings, written)
    _add_stage(
        program,
        index,
        [*varyings, *given],
        sized,
        inputs,
        number,
    )
    places[0].attributes = [
        attribute for attribute in places[0].attributes if attribute.name == "input"
    ] + [A.AttributeNode(_PLACE, [])]
    return True


def _structs(program, stage):
    return {
        struct.name: struct
        for struct in [
            *(program.structs or []),
            *(getattr(stage, "local_structs", None) or []),
        ]
    }


def _variables(stage, direction):
    """The interface variables of ``stage``, which SPIR-V input has in place of parameters and results."""
    return [
        node
        for node in getattr(stage, "local_variables", None) or []
        if direction in _names(node)
    ]


def _members(declared, structs):
    """The nodes of ``declared`` with the members of the structures among them; ``None`` for a structure in one."""
    found = []
    for node in declared:
        struct = structs.get(type_name(_type(node)))
        if struct is None or _is_bound(node):
            found.append(node)
            continue
        members = struct.members or []
        if any(type_name(_type(member)) in structs for member in members):
            return None
        found.extend(members)
    return found


def _names(node):
    return {
        str(getattr(attribute, "name", "")).lower()
        for attribute in getattr(node, "attributes", None) or []
    }


def _is_bound(node):
    """Whether the host binds ``node``, or it is a colour of the frame buffer (``@color(0)``, no ``COLOR``)."""
    return any(
        str(getattr(attribute, "name", "")) in _BOUND
        and not (attribute.name == "color" and not attribute.arguments)
        for attribute in getattr(node, "attributes", None) or []
    )


def _is(node, *names):
    return any(
        glsl_builtin_name(attribute) in names
        for attribute in getattr(node, "attributes", None) or []
    )


def _type(node):
    return member_type(node) or getattr(node, "var_type", None)


def _semantic(node):
    """The semantic of a parameter, a member or an interface variable."""
    if not _DIRECTIONS & _names(node):
        return semantic(node)
    plain = A.StructMemberNode(
        node.name,
        _type(node),
        attributes=[each for each in node.attributes if each.name not in _DIRECTIONS],
    )
    return semantic(plain)


def _key(node):
    """The built-in that ``node`` holds, or the node itself."""
    names = (glsl_builtin_name(attribute) for attribute in node.attributes or [])
    return next((name for name in names if name), id(node))


def _is_varying(node):
    return not (
        str(_semantic(node)).upper().startswith("SV_")
        or any(glsl_builtin_name(attribute) for attribute in node.attributes or [])
        or _is_bound(node)
        or (isinstance(node, A.ParameterNode) and not node.attributes)
    )


def _written(program, found, varyings):
    """The members that each vertex shader for these points writes, or ``None`` when they can't share a stage.

    These are the vertex shaders that write every one of ``varyings``: those with a point size, when there are any.
    The list is empty when the vertex shader is in another file.
    """
    written = []
    for stage in found:
        if stage_name(stage) != "vertex":
            continue
        structs = _structs(program, stage)
        entry = getattr(stage, "entry_point", None)
        struct = structs.get(type_name(getattr(entry, "return_type", None)))
        members = [
            *((struct.members or []) if struct is not None else []),
            *(_members(_variables(stage, "output"), structs) or []),
        ]
        linked = [node for node in members if _is_varying(node)]
        if {*_keys(linked)} >= {*_keys(varyings)}:
            written.append(members)
    sized = [
        members
        for members in written
        if any(_is(node, "gl_PointSize") for node in members)
    ]
    written = sized or written
    kinds = {
        tuple((node.name, str(_type(node))) for node in members if _is(node, *_PASSED))
        for members in written
    }
    return written if len(kinds) < 2 else None


def _locations(nodes):
    return allocate_locations(
        [(_stated(node), location_span(_type(node))) for node in nodes]
    )


def _stated(node):
    fixed = explicit_location(node)
    return semantic_location(_semantic(node)) if fixed is None else fixed


def _keys(nodes):
    """What links each varying of ``nodes``: its semantic, or its location."""
    return [
        (_semantic(node) or "").upper() or location
        for node, location in zip(nodes, _locations(nodes))
    ]


def _state_locations(varyings, written):
    """State the locations that the members have by their order: the new stage has some of them only."""
    for nodes in [
        varyings,
        *([node for node in members if _is_varying(node)] for members in written),
    ]:
        for node, location in zip(nodes, _locations(nodes)):
            if _semantic(node) is None and explicit_location(node) is None:
                node.attributes = [
                    A.AttributeNode("location", [int_literal(location)]),
                    *(node.attributes or []),
                ]


def _add_stage(program, index, passed, sized, inputs, number):
    from ..lexer import Lexer
    from ..parser import Parser

    names = FreshNames(program)
    suffix = f"_{number + 1}" if number else ""
    given = {
        key: names(name + suffix)
        for key, name in {
            "input": "PointSpriteInput",
            "output": "PointSpriteOutput",
            "entry": "expand_points",
        }.items()
    }
    viewport = _viewport(program, names)
    width = "center[0].size" if sized else "1.0"
    # A structure that is the output of the vertex shader too has a point size.
    resized = any(_is(node, "gl_PointSize") for node in inputs)
    numbered = any(_is(node, "gl_PrimitiveID") for node in inputs)
    text = _STAGE.format(
        **given,
        size="float size @gl_PointSize;" if sized else "",
        primitive_in=", uint primitive @gl_PrimitiveID" if numbered else "",
        primitive_out="uint primitive @gl_PrimitiveID;" if numbered else "",
        primitive_copy="next.primitive = primitive;" if numbered else "",
        size_out="float size @gl_PointSize;" if resized else "",
        size_copy=f"next.size = {width};" if resized else "",
        width=f"max({width}, 1.0)" if sized else width,
        viewport=viewport,
        place=_PLACE,
    )
    parsed = Parser(Lexer(text).tokens).parse()
    received, sent = parsed.structs
    geometry = stages(parsed)[0]
    geometry.entry_point.add_annotation(POINT_SPRITES, index)
    loop = geometry.entry_point.body.statements[-1]
    append = loop.body.statements.pop()
    copied = dict(_OWN)
    taken = {*copied.values()}
    # A vertex shader writes its varyings before the system values.
    for place, node in enumerate(passed):
        name = node.name
        while name in taken:
            name += "_"
        taken.add(name)
        for struct in (received, sent):
            struct.members.insert(
                place,
                A.StructMemberNode(
                    name=name,
                    member_type=clone(_type(node)),
                    attributes=[
                        clone(attribute)
                        for attribute in node.attributes or []
                        if attribute.name not in _DIRECTIONS
                    ],
                ),
            )
        loop.body.statements.append(_copy(name))
        copied[_key(node)] = name
    loop.body.statements.append(append)
    # The fragment shader's order, which gives both sides the same registers.
    order = [copied.get(_key(node)) for node in inputs]
    sent.members.sort(
        key=lambda member: (
            order.index(member.name) if member.name in order else len(order)
        )
    )
    program.structs = [*(program.structs or []), received, sent]
    program.stages.append(next(iter(parsed.stages)), geometry)


def _viewport(program, names):
    """The member that holds the size of the viewport in pixels."""
    for buffer in program.cbuffers or []:
        if buffer.name == VIEWPORT and (buffer.annotations or {}).get(POINT_SPRITES):
            return buffer.members[0].name
    name = names("point_sprite_viewport")
    buffer = A.StructNode(
        VIEWPORT,
        [
            A.StructMemberNode(
                name=name, member_type=A.VectorType(A.PrimitiveType("float"), 2)
            )
        ],
    )
    buffer.add_annotation(POINT_SPRITES, True)
    program.cbuffers = [*(program.cbuffers or []), buffer]
    return name


def _copy(name):
    source = A.ArrayAccessNode(A.IdentifierNode("center"), int_literal(0))
    return A.ExpressionStatementNode(
        A.AssignmentNode(
            A.MemberAccessNode(A.IdentifierNode("next"), name),
            A.MemberAccessNode(source, name),
        )
    )
