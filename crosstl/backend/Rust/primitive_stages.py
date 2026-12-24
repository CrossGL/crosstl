"""Geometry and tessellation entry points of rust-gpu, in CrossGL's GLSL form.

rust-gpu declares the interface of these stages as entry parameters: an array taken by value (``color: [Vec4; 3]``)
is an input with one element per vertex of the primitive or patch, and a ``&mut`` parameter an output. CrossGL writes
them as GLSL 4.60 does (sections 4.3.4, 4.3.6, 4.4.1 and 4.4.2), with stage-level ``in`` and ``out`` declarations,
the built-ins by name, and stage layouts for the execution modes::

    #[spirv(geometry(input_lines, output_points, output_vertices = 1))]
    fn main(#[spirv(position)] position: [Vec4; 2], color: [Vec4; 2],
            #[spirv(position)] out_position: &mut Vec4, out_color: &mut Vec4)

    geometry {
        layout(lines) in;
        layout(points, max_vertices = 1) out;
        in vec4 color[2] @ location(0);
        out vec4 out_color @ location(0);
        void main() {
            vec4 position[2];
            position[0] = gl_in[0].gl_Position;
            position[1] = gl_in[1].gl_Position;

A parameter that is a built-in of the same type is read and written under the built-in's own name; one of another type
(``invocation_id`` is a ``u32`` in Rust and an ``int`` in GLSL), or one the body may change, is copied to a local.

GLSL states the domain, spacing, winding and point mode in the evaluation stage. A control stage that states them
keeps them as HLSL's hull attributes (``@domain``, ``@partitioning`` and ``@outputtopology``).

Refused, with the mode or parameter named: a geometry stage without its primitives or vertex count, a built-in with no form here, and the
vertex positions a tessellation control stage writes.
"""

from __future__ import annotations

import re

__all__ = ["PRIMITIVE_STAGES", "RustPrimitiveStageMixin"]

PRIMITIVE_STAGES = frozenset(
    {"geometry", "tessellation_control", "tessellation_evaluation"}
)

# rust-gpu execution mode -> (layout direction, layout entry); ``{}`` takes the mode's value.
_GEOMETRY_MODES = {
    "input_points": ("in", "points"),
    "input_lines": ("in", "lines"),
    "input_lines_adjacency": ("in", "lines_adjacency"),
    "triangles": ("in", "triangles"),
    "input_triangles_adjacency": ("in", "triangles_adjacency"),
    "invocations": ("in", "invocations = {}"),
    "output_points": ("out", "points"),
    "output_line_strip": ("out", "line_strip"),
    "output_triangle_strip": ("out", "triangle_strip"),
    "output_vertices": ("out", "max_vertices = {}"),
}
_EVALUATION_MODES = {
    "triangles": ("in", "triangles"),
    "quads": ("in", "quads"),
    "isolines": ("in", "isolines"),
    "spacing_equal": ("in", "equal_spacing"),
    "spacing_fraction_even": ("in", "fractional_even_spacing"),
    "spacing_fraction_odd": ("in", "fractional_odd_spacing"),
    "vertex_order_cw": ("in", "cw"),
    "vertex_order_ccw": ("in", "ccw"),
    "point_mode": ("in", "point_mode"),
}
# A control stage's modes as HLSL hull attributes.
_CONTROL_ATTRIBUTES = {
    "triangles": ("domain", "tri"),
    "quads": ("domain", "quad"),
    "isolines": ("domain", "isoline"),
    "spacing_equal": ("partitioning", "integer"),
    "spacing_fraction_even": ("partitioning", "fractional_even"),
    "spacing_fraction_odd": ("partitioning", "fractional_odd"),
    "vertex_order_cw": ("outputtopology", "triangle_cw"),
    "vertex_order_ccw": ("outputtopology", "triangle_ccw"),
    "point_mode": ("outputtopology", "point"),
}
_MODES = {
    "geometry": _GEOMETRY_MODES,
    "tessellation_control": {"output_vertices": ("out", "vertices = {}")},
    "tessellation_evaluation": _EVALUATION_MODES,
}
# What each stage names once, and a geometry stage always (a tessellation stage may leave it to the other one): (what it is called in the diagnostic, the modes that name it).
_REQUIRED = {
    "geometry": (
        (
            "an input primitive",
            tuple(
                mode
                for mode, (direction, _entry) in _GEOMETRY_MODES.items()
                if direction == "in" and mode != "invocations"
            ),
        ),
        (
            "an output primitive",
            ("output_points", "output_line_strip", "output_triangle_strip"),
        ),
        ("output_vertices", ("output_vertices",)),
    ),
    "tessellation_control": (("output_vertices", ("output_vertices",)),),
    "tessellation_evaluation": (("a domain", ("triangles", "quads", "isolines")),),
}

# rust-gpu built-in, as the importer names it -> (GLSL built-in, its CrossGL type), per direction and stage.
_COMMON_INPUTS = {"gl_InvocationID": ("gl_InvocationID", "int")}
_TESSELLATION_INPUTS = {
    "gl_PatchVerticesIn": ("gl_PatchVerticesIn", "int"),
    "gl_PrimitiveID": ("gl_PrimitiveID", "int"),
}
_LEVELS = {
    "gl_TessLevelOuter": ("gl_TessLevelOuter", "float[4]"),
    "gl_TessLevelInner": ("gl_TessLevelInner", "float[2]"),
}
_VERTEX_OUTPUTS = {
    "gl_Position": ("gl_Position", "vec4"),
    "gl_PointSize": ("gl_PointSize", "float"),
}
_BUILTINS = {
    ("geometry", ""): {
        **_COMMON_INPUTS,
        "gl_PrimitiveID": ("gl_PrimitiveIDIn", "int"),
    },
    ("geometry", "out"): {
        **_VERTEX_OUTPUTS,
        "gl_PrimitiveID": ("gl_PrimitiveID", "int"),
        "gl_Layer": ("gl_Layer", "int"),
        "gl_ViewportIndex": ("gl_ViewportIndex", "int"),
    },
    ("tessellation_control", ""): {**_COMMON_INPUTS, **_TESSELLATION_INPUTS},
    ("tessellation_control", "out"): _LEVELS,
    ("tessellation_evaluation", ""): {
        **_TESSELLATION_INPUTS,
        **_LEVELS,
        "gl_TessCoord": ("gl_TessCoord", "vec3"),
    },
    ("tessellation_evaluation", "out"): _VERTEX_OUTPUTS,
}
# The built-ins GLSL reads from each vertex of ``gl_in``, with the type of one element.
_PER_VERTEX_INPUTS = {"gl_Position": "vec4", "gl_PointSize": "float"}
_ARRAY = re.compile(r"(\w+)\[(\d+)\]")


class RustPrimitiveStageMixin:
    """Writes the modes and the interface of a geometry or tessellation entry point."""

    def primitive_stage_layouts(self, func, shader_type):
        """The stage layout lines of ``func``'s execution modes."""
        known, found = _MODES[shader_type], {}
        for mode, value in self.stage_execution_mode_values(
            func.attributes, shader_type
        ):
            if mode not in known and not (
                shader_type == "tessellation_control" and mode in _CONTROL_ATTRIBUTES
            ):
                self.refuse_import(
                    f"#[spirv({shader_type}({mode}))] on '{func.name}': the execution mode has no CrossGL "
                    "spelling in this stage"
                )
            found[mode] = value
        for described, modes in _REQUIRED[shader_type]:
            count = len([mode for mode in modes if mode in found])
            if count > 1 or (count == 0 and shader_type == "geometry"):
                self.refuse_import(
                    f"#[spirv({shader_type}(...))] on '{func.name}' has to name {described} once"
                )
        entries = {"in": [], "out": []}
        for mode, value in found.items():
            if mode not in known:
                continue
            direction, entry = known[mode]
            if "{}" in entry and not str(value or "").isdigit():
                self.refuse_import(
                    f"#[spirv({shader_type}({mode}))] on '{func.name}' takes an integer literal"
                )
            entries[direction].append(entry.format(value))
        if shader_type == "tessellation_control":
            # The winding does not apply to points, so point_mode replaces it.
            attributes = dict(
                _CONTROL_ATTRIBUTES[mode]
                for mode in sorted(found, key="point_mode".__eq__)
                if mode in _CONTROL_ATTRIBUTES
            )
            self.entry_attributes = "".join(
                f'@{name}("{value}") ' for name, value in attributes.items()
            )
        return [
            f"layout({', '.join(names)}) {direction};"
            for direction, names in entries.items()
            if names
        ]

    def bind_primitive_stage_parameter(
        self, param, param_type, name, semantic, shader_type
    ):
        """The CrossGL name of an interface parameter of a geometry or tessellation entry, else ``None``.

        A user value becomes a stage-level declaration. The assignments that read built-ins into locals are added to
        ``entry_prologue``.
        """
        if shader_type not in PRIMITIVE_STAGES:
            return None
        raw_type = str(getattr(param, "vtype", "")).strip()
        mutable = re.match(r"&\s*(?:'\w+\s+)?mut\b", raw_type) is not None
        direction = "out" if mutable else ""
        crossgl_type = str(self.map_type(param_type))
        builtin = re.search(r"\bgl_\w+", semantic or "")
        if builtin is None:
            self.entry_stage_declarations.append(
                f"{direction or 'in'} {self.format_typed_declarator(param_type, name)}{semantic};"
            )
            return name
        array = _ARRAY.fullmatch(crossgl_type)
        element = _PER_VERTEX_INPUTS.get(builtin[0])
        if direction == "" and element and array and array[1] == element:
            self.entry_prologue.append(
                f"{self.format_typed_declarator(param_type, name)};"
            )
            self.entry_prologue.extend(
                f"{name}[{index}] = gl_in[{index}].{builtin[0]};"
                for index in range(int(array[2]))
            )
            return name
        target = _BUILTINS[(shader_type, direction)].get(builtin[0])
        if target is None:
            self.refuse_import(
                f"stage interface: '{param.name}' is {builtin[0]}, which has no form here as "
                f"{'an output' if mutable else 'an input'} of type {crossgl_type} of a {shader_type} entry point"
            )
            return name
        builtin_name, builtin_type = target
        integers = {crossgl_type, builtin_type} <= {"int", "uint"}
        if crossgl_type != builtin_type and not (integers and not mutable):
            self.refuse_import(
                f"stage interface: '{param.name}' is {builtin_name}, a {builtin_type}, and has the type "
                f"{crossgl_type}"
            )
            return name
        if crossgl_type == builtin_type and (
            mutable or not getattr(param, "is_mutable", False)
        ):
            return builtin_name
        value = (
            builtin_name
            if crossgl_type == builtin_type
            else f"{crossgl_type}({builtin_name})"
        )
        self.entry_prologue.append(f"{crossgl_type} {name} = {value};")
        return name
