"""Tessellation entry points for rust-gpu, written from CrossGL's GLSL form of the tessellation stages.

CrossGL writes a tessellation stage either the way GLSL 4.60 does (sections 4.3.6, 4.4.1.2, 4.4.2.1, 7.1.2 and
7.1.3), with stage layouts, module-scope per-vertex arrays and the ``gl_TessLevel*`` built-ins::

    in vec4 inPosition[] @location(0);
    out vec4 outPosition[3] @location(0);
    tessellation_control {
        layout(vertices = 3) out;
        void main() {
            outPosition[gl_InvocationID] = inPosition[gl_InvocationID];
            gl_TessLevelOuter[0] = 1.0;
        }
    }

or the way HLSL does, with a hull entry point that returns one control point and names a patch-constant function,
and a domain entry point that takes the patch constants and the output patch. The HLSL form is first rewritten into
the GLSL form by :func:`..semantics.tessellation_patches.lower_tessellation_patches`, which the generator runs on a
copy of the program; the stage keeps its ``@domain``, ``@partitioning`` and ``@outputtopology`` attributes.

rust-gpu (0.11) declares each stage as one entry point, ``#[spirv(tessellation_control(output_vertices = 3,
triangles, spacing_equal, vertex_order_cw))]`` or ``#[spirv(tessellation_evaluation(quads, spacing_fraction_odd,
vertex_order_ccw, point_mode))]``, whose parameters are the interface (rustc_codegen_spirv/src/symbols.rs,
``EXECUTION_MODES`` and ``BUILTINS``): a per-vertex input is an array taken by value, ``[Vec4; 32]``, a control
stage's per-vertex output a ``&mut [Vec4; 3]`` reference it writes at its invocation's element, an evaluation
stage's output a ``&mut Vec4``. :func:`plan_rust_tessellation_interface` gives each of these values, and each
tessellation built-in the program names (``gl_InvocationID``, ``gl_PatchVerticesIn``, ``gl_PrimitiveID``,
``gl_TessCoord``, ``gl_TessLevelOuter``, ``gl_TessLevelInner``, ``gl_Position``, ``gl_PointSize``), an
entry-parameter record that :func:`.rust_resource_bindings.resource_parameters` threads to the helpers that use it.
A user value keeps its explicit location, and the others take the first free ones in declaration order
(:func:`.stage_io_semantic_locations.allocate_locations`). An unsized per-vertex input has ``gl_MaxPatchVertices``
elements, 32, as glslang and the SPIR-V generator declare it (Vulkan's minimum ``maxTessellationPatchSize``); an
unsized control-stage output has the output patch's vertex count. An HLSL hull input instead keeps the declared
``InputPatch`` length, and a domain input keeps its ``OutputPatch`` length, including per-vertex built-ins.

The execution modes follow the SPIR-V generator (``spirv_stage_builtins``): the domain, spacing, vertex order and
point mode come from the stage's attributes or input layout, and an evaluation stage takes those it does not state
from the program's control stage. A GLSL evaluation stage, one whose input layout states its domain, takes GLSL's
``equal_spacing`` and ``ccw`` defaults; an HLSL domain stage leaves what it does not state to its hull. In a program
with both stages the evaluation stage's level built-ins, which the control stage writes, are renamed so that each
entry point binds its own. ``barrier()`` in a control stage is the ``OpControlBarrier`` glslang writes for it
(Workgroup execution scope, Invocation memory scope, no semantics), since Vulkan limits the Workgroup memory scope
to compute-like stages.

Refused, with the value named: an entry point that keeps parameters or a result, ``patch in`` and ``patch out``
user varyings (the level built-ins alone carry ``Patch``), ``pow2`` partitioning (SPIR-V has no such spacing), interpolation
modes rust-gpu has no attribute for (``noperspective``, ``centroid``, ``sample``), a per-vertex value that is not an
array, module-scope inputs and outputs in a program with another graphics stage (they would belong to no single
entry point), a control stage without an output vertex count, and a program whose two stages both leave the domain
unstated.
"""

from __future__ import annotations

import copy

from ..ast import (
    ArrayAccessNode,
    ArrayType,
    AssignmentNode,
    BinaryOpNode,
    IdentifierNode,
    LiteralNode,
    PrimitiveType,
    VariableNode,
    VectorType,
)
from ..semantics.stage_varyings import explicit_location, location_span
from ..semantics.tessellation_patches import lower_tessellation_patches
from .ast_walk import walk_ast_values
from .rust_gpu_geometry import STAGE_INPUT_KIND, STAGE_OUTPUT_KIND
from .rust_gpu_interface import workgroup_type_name
from .rust_gpu_per_vertex import per_vertex_builtin_type, per_vertex_builtins
from .stage_io_semantic_locations import allocate_locations
from .stage_utils import normalize_stage_name

__all__ = [
    "TESSELLATION_STAGES",
    "generate_rust_tessellation_call",
    "lower_rust_tessellation_program",
    "plan_rust_tessellation_interface",
    "refuse_rust_tessellation_entry",
    "rust_tessellation_stage_attribute",
    "rust_tessellation_level",
]

CONTROL = "tessellation_control"
EVALUATION = "tessellation_evaluation"
TESSELLATION_STAGES = frozenset({CONTROL, EVALUATION})
# gl_MaxPatchVertices: the element count GLSL gives an unsized per-vertex input of a tessellation stage.
MAX_PATCH_VERTICES = 32

_DOMAINS = {
    "tri": "triangles",
    "triangle": "triangles",
    "triangles": "triangles",
    "quad": "quads",
    "quads": "quads",
    "isoline": "isolines",
    "isolines": "isolines",
}
_SPACINGS = {
    "integer": "spacing_equal",
    "equal": "spacing_equal",
    "equal_spacing": "spacing_equal",
    "fractional_even": "spacing_fraction_even",
    "fractional_even_spacing": "spacing_fraction_even",
    "fractional_odd": "spacing_fraction_odd",
    "fractional_odd_spacing": "spacing_fraction_odd",
}
_ORDERS = {
    "cw": "vertex_order_cw",
    "triangle_cw": "vertex_order_cw",
    "ccw": "vertex_order_ccw",
    "triangle_ccw": "vertex_order_ccw",
}
_POINTS = frozenset({"point", "points", "point_mode"})
# The tessellation built-ins (GLSL 4.60 sections 7.1.2 and 7.1.3): CrossGL name -> (rust-gpu built-in, CrossGL type).
_LEVELS = {
    "gl_TessLevelOuter": ("tess_level_outer", "float[4]"),
    "gl_TessLevelInner": ("tess_level_inner", "float[2]"),
}
_SHARED_INPUTS = {
    "gl_PatchVerticesIn": ("patch_vertices", "int"),
    "gl_PrimitiveID": ("primitive_id", "int"),
}
_INPUT_BUILTINS = {
    CONTROL: {**_SHARED_INPUTS, "gl_InvocationID": ("invocation_id", "int")},
    EVALUATION: {
        **_SHARED_INPUTS,
        **_LEVELS,
        "gl_TessCoord": ("tess_coord", "vec3"),
    },
}
_OUTPUT_BUILTINS = {
    CONTROL: dict(_LEVELS),
    EVALUATION: {
        "gl_Position": ("position", "vec4"),
        "gl_PointSize": ("point_size", "float"),
    },
}
_OTHER_GRAPHICS_STAGES = frozenset(
    {"vertex", "fragment", "geometry", "mesh", "task", "amplification", "object"}
)
_UNSUPPORTED_INTERPOLATION = ("noperspective", "centroid", "sample")
_DIRECTIONS = {"in": "in", "input": "in", "out": "out", "output": "out"}
_STAGE_LABELS = {CONTROL: "tessellation control", EVALUATION: "tessellation evaluation"}


def _names(items):
    return [str(getattr(item, "name", item)).lower() for item in items or []]


def _direction(node):
    """``"in"`` or ``"out"`` for a stage input or output declaration, else ``None``."""
    if not isinstance(node, VariableNode):
        return None
    for name in _names(getattr(node, "qualifiers", None)) + _names(
        getattr(node, "attributes", None)
    ):
        if name in _DIRECTIONS:
            return _DIRECTIONS[name]
    return None


def _literal(node):
    """The value of an integer literal (``3``, ``3u``), else ``None``."""
    value = node.value if isinstance(node, LiteralNode) else node
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip().rstrip("uU") if isinstance(value, str) else ""
    return int(text) if text.isdigit() else None


def _argument_text(argument):
    value = getattr(argument, "name", None)
    if value is None:
        value = getattr(argument, "value", argument)
    return str(value).strip().strip("\"'").lower()


def _tessellation_stages(ast):
    """``{stage name: stage}`` of the tessellation stage blocks of ``ast``."""
    found = {}
    for stage_type, stage in (getattr(ast, "stages", None) or {}).items():
        name = normalize_stage_name(stage_type)
        if name in TESSELLATION_STAGES:
            found[name] = stage
    return found


def lower_rust_tessellation_program(ast):
    """A copy of ``ast`` whose HLSL-style tessellation stages are in GLSL's form, or ``ast`` itself."""
    if not _tessellation_stages(ast):
        return ast
    ast = copy.deepcopy(ast)
    lower_tessellation_patches(ast, "rust")
    _rename_evaluation_levels(ast)
    return ast


def _rename_evaluation_levels(ast):
    """Give the evaluation stage's level built-ins their own names when the control stage writes them too."""
    stages = _tessellation_stages(ast)
    if len(stages) != 2:
        return
    taken = {
        value.name
        for value in walk_ast_values(ast)
        if isinstance(value, IdentifierNode)
    }
    stage = stages[EVALUATION]
    functions = [getattr(stage, "entry_point", None)]
    functions += list(getattr(stage, "local_functions", None) or [])
    for name in _LEVELS:
        renamed = f"{name}In"
        while renamed in taken:
            renamed += "_"
        for function in functions:
            for value in walk_ast_values(function):
                if isinstance(value, IdentifierNode) and value.name == name:
                    value.name = renamed
        stage.rust_renamed_levels = dict(
            getattr(stage, "rust_renamed_levels", {}), **{renamed: name}
        )


def _attribute(entry, name):
    """The lower-cased text of ``entry``'s ``@name(value)`` attribute, else ``None``."""
    for attribute in getattr(entry, "attributes", None) or []:
        if str(getattr(attribute, "name", "")).lower() == name:
            arguments = getattr(attribute, "arguments", None) or []
            return _argument_text(arguments[0]) if arguments else ""
    return None


def _layout_entries(stage, direction):
    """``{name: integer value or None}`` of ``stage``'s layout qualifiers in ``direction``."""
    entries = {}
    for layout in getattr(stage, "layout_qualifiers", None) or []:
        if _DIRECTIONS.get(str(getattr(layout, "direction", "")).lower()) != direction:
            continue
        for entry in getattr(layout, "entries", None) or []:
            arguments = getattr(entry, "arguments", None) or []
            entries[str(getattr(entry, "name", entry)).lower()] = (
                _literal(arguments[0]) if arguments else None
            )
    return entries


class _Modes:
    """The execution modes of one tessellation stage, read from it and from the program's other stage."""

    def __init__(self, generator, name, stage, other):
        self.generator = generator
        self.name = name
        self.sources = [stage] + ([other] if other is not None else [])

    def first(self, read):
        for source in self.sources:
            found = read(source)
            if found is not None:
                return found
        return None

    def domain(self):
        def read(source):
            entry = getattr(source, "entry_point", None)
            for attribute in ("domain", "outputtopology"):
                value = _attribute(entry, attribute)
                if value in _DOMAINS:
                    return _DOMAINS[value]
                if attribute == "domain" and value is not None:
                    self.generator.refuse_lowering(
                        f"stage: tessellation domain '{value}' is not tri, quad or isoline"
                    )
            for flag in _layout_entries(source, "in"):
                if flag in _DOMAINS:
                    return _DOMAINS[flag]
            return None

        return self.first(read)

    def spacing(self):
        def read(source):
            value = _attribute(getattr(source, "entry_point", None), "partitioning")
            if value in _SPACINGS:
                return _SPACINGS[value]
            if value is not None:
                self.generator.refuse_lowering(
                    f"stage: tessellation partitioning '{value}' has no SPIR-V spacing; rust-gpu spaces "
                    "integer, fractional_even or fractional_odd"
                )
            for flag in _layout_entries(source, "in"):
                if flag in _SPACINGS:
                    return _SPACINGS[flag]
            return None

        return self.first(read)

    def order(self):
        def read(source):
            value = _attribute(getattr(source, "entry_point", None), "outputtopology")
            if value in _ORDERS:
                return _ORDERS[value]
            for flag in _layout_entries(source, "in"):
                if flag in _ORDERS:
                    return _ORDERS[flag]
            return None

        return self.first(read)

    def point_mode(self):
        for source in self.sources:
            if (
                _attribute(getattr(source, "entry_point", None), "outputtopology")
                in _POINTS
            ):
                return True
            if "point_mode" in _layout_entries(source, "in"):
                return True
        return False

    def glsl_defaults(self):
        """Whether the stage is a GLSL evaluation shader, whose unstated spacing and winding take GLSL's defaults."""
        stage = self.sources[0]
        if _attribute(getattr(stage, "entry_point", None), "domain") is not None:
            return False
        return any(flag in _DOMAINS for flag in _layout_entries(stage, "in"))


def _output_vertices(generator, stage):
    for direction in ("out", "in"):
        count = _layout_entries(stage, direction).get("vertices")
        if count:
            return count
    count = _attribute(getattr(stage, "entry_point", None), "outputcontrolpoints")
    if count is not None and _literal(count):
        return _literal(count)
    generator.refuse_lowering(
        "stage: a tessellation control stage states its output patch size (layout(vertices = N) out), which "
        "rust-gpu's output_vertices needs"
    )
    return None


def _stage_modes(generator, name, stage, other, stage_count):
    """The rust-gpu execution modes of the tessellation ``stage`` named ``name``."""
    modes = []
    if name == CONTROL:
        count = _output_vertices(generator, stage)
        if count is None:
            return modes, None
        modes.append(f"output_vertices = {count}")
        reader = _Modes(generator, name, stage, None)
    else:
        count = None
        reader = _Modes(generator, name, stage, other)
    domain = reader.domain()
    if domain is None and stage_count == 2 and name == EVALUATION:
        generator.refuse_lowering(
            "stage: neither tessellation stage states a domain (triangles, quads or isolines), and Vulkan needs "
            "one of them to"
        )
    defaults = name == EVALUATION and reader.glsl_defaults()
    spacing = reader.spacing() or ("spacing_equal" if defaults else None)
    order = reader.order()
    if order is None and defaults and domain != "isolines":
        order = "vertex_order_ccw"
    modes += [mode for mode in (domain, spacing, order) if mode]
    if reader.point_mode():
        modes.append("point_mode")
    return modes, count


def _interpolation(generator, node):
    """The rust-gpu attributes of ``node``'s interpolation, or ``None`` when rust-gpu has no attribute for it."""
    names = set(_names(getattr(node, "qualifiers", None))) | set(
        _names(getattr(node, "attributes", None))
    )
    for mode in _UNSUPPORTED_INTERPOLATION:
        if mode in names:
            generator.refuse_lowering(
                f"stage: tessellation value '{node.name}' is {mode}; rust-gpu has no attribute for that "
                "interpolation"
            )
            return None
    return ["flat"] if names & {"flat", "nointerpolation"} else []


def _value_type(generator, name, node, direction, output_vertices):
    """The CrossGL type of the entry parameter for the stage value ``node``, or ``None`` after a refusal."""
    var_type = getattr(node, "var_type", None)
    per_vertex = direction == "in" or name == CONTROL
    label = _STAGE_LABELS[name]
    if not per_vertex:
        return generator.rust_variable_source_type(node)
    if not isinstance(var_type, ArrayType):
        generator.refuse_lowering(
            f"stage: {label} value '{node.name}' is not an array of one value per control point"
        )
        return None
    size = _literal(getattr(var_type, "size", None))
    if size is None:
        size = output_vertices if direction == "out" else MAX_PATCH_VERTICES
    if size is None:
        return None
    return generator.rust_per_vertex_type(var_type.element_type, size)


def _declared_values(generator, ast, name, stage, output_vertices, stage_names):
    """``(node, direction, CrossGL type, location span)`` of the stage's own inputs and outputs."""
    label = _STAGE_LABELS[name]
    candidates = [(node, True) for node in getattr(ast, "global_variables", None) or []]
    candidates += [
        (node, False) for node in getattr(stage, "local_variables", None) or []
    ]
    values = []
    ambiguous = len(stage_names & (TESSELLATION_STAGES | _OTHER_GRAPHICS_STAGES)) > 1
    for node, module_scope in candidates:
        direction = _direction(node)
        if direction is None:
            continue
        if module_scope and ambiguous:
            generator.refuse_lowering(
                f"stage interface: module-scope {direction}put '{node.name}' of a program with a {label} stage "
                "and another graphics stage belongs to no single rust-gpu entry point"
            )
            continue
        if "patch" in _names(getattr(node, "qualifiers", None)):
            generator.refuse_lowering(
                f"stage: {label} value '{node.name}' is a per-patch value; rust-gpu has no Patch decoration for "
                "an entry-point parameter"
            )
            continue
        type_name = _value_type(generator, name, node, direction, output_vertices)
        if type_name is None:
            continue
        var_type = getattr(node, "var_type", None)
        element = var_type.element_type if isinstance(var_type, ArrayType) else var_type
        values.append((node, direction, type_name, location_span(element)))
    return values


def _crossgl_type(type_name):
    if type_name.endswith("]"):
        element, size = type_name[:-1].split("[")
        return ArrayType(
            _crossgl_type(element), LiteralNode(int(size), PrimitiveType("int"))
        )
    if type_name.startswith("vec"):
        return VectorType(PrimitiveType("float"), int(type_name[3:]))
    return PrimitiveType(type_name)


def _builtin_record(name, builtin, type_name, kind):
    node = VariableNode(name, _crossgl_type(type_name))
    if kind == STAGE_OUTPUT_KIND:
        type_name = workgroup_type_name(type_name)
    return {"node": node, "type_name": type_name, "kind": kind, "attribute": builtin}


def _pointwise_scale(stage, values, count):
    """Mark the short input prefix read by every control invocation.

    A dynamic read of an unsized input makes rust-gpu copy all 32 points.
    Only the first unconditional statement is known to run on every lane.
    When it scales its own point, the complete set of reads is 0..count-1.
    Keep the declared array width and avoid unrolling large patches.
    """
    if count not in (2, 3, 4):
        return
    entry = getattr(stage, "entry_point", None)
    body = getattr(getattr(entry, "body", None), "statements", ())
    if not body:
        return
    store = getattr(body[0], "expression", body[0])
    if not isinstance(store, AssignmentNode) or store.operator != "=":
        return
    value = store.value
    if not isinstance(value, BinaryOpNode) or value.operator != "*":
        return
    for point in (store.target, value.left):
        if not (
            isinstance(point, ArrayAccessNode)
            and isinstance(point.array_expr, IdentifierNode)
            and isinstance(point.index_expr, IdentifierNode)
            and point.index_expr.name == "gl_InvocationID"
        ):
            return
    inputs = {
        node.name
        for node, direction, _, _ in values
        if direction == "in" and node.var_type.size is None
    }
    outputs = {node.name for node, direction, _, _ in values if direction == "out"}
    if value.left.array_expr.name in inputs and store.target.array_expr.name in outputs:
        value.left.rust_control_prefix = count


def _plan_stage(generator, ast, name, stage, other, stage_names, interface):
    """Add the records of one tessellation stage's interface to ``interface`` and return its execution modes."""
    modes, output_vertices = _stage_modes(
        generator, name, stage, other, len(_tessellation_stages(ast))
    )
    values = _declared_values(generator, ast, name, stage, output_vertices, stage_names)
    if name == CONTROL:
        _pointwise_scale(stage, values, output_vertices)
    for direction, kind in (("in", STAGE_INPUT_KIND), ("out", STAGE_OUTPUT_KIND)):
        group = [value for value in values if value[1] == direction]
        locations = allocate_locations(
            [(explicit_location(node), span) for node, _d, _t, span in group]
        )
        for (node, _direction_name, type_name, _span), location in zip(
            group, locations
        ):
            interpolation = _interpolation(generator, node)
            if interpolation is None:
                continue
            if kind == STAGE_OUTPUT_KIND:
                type_name = workgroup_type_name(type_name)
            interface[node.name] = {
                "node": node,
                "type_name": type_name,
                "kind": kind,
                "attribute": ", ".join(interpolation + [f"location = {location}"]),
            }
    referenced = _stage_identifiers(ast, stage)
    renamed = getattr(stage, "rust_renamed_levels", {})
    inputs = {
        **_INPUT_BUILTINS[name],
        **per_vertex_builtins("gl_in", MAX_PATCH_VERTICES),
    }
    for symbol, member in getattr(stage, "rust_patch_inputs", {}).items():
        inputs[symbol] = per_vertex_builtin_type(member, stage.rust_input_points)
    outputs = _OUTPUT_BUILTINS[name]
    if name == CONTROL and output_vertices:
        outputs = {**outputs, **per_vertex_builtins("gl_out", output_vertices)}
    for builtins, kind in ((inputs, STAGE_INPUT_KIND), (outputs, STAGE_OUTPUT_KIND)):
        for builtin_name in sorted(builtins):
            used = [alias for alias, base in renamed.items() if base == builtin_name]
            spelling = used[0] if used else builtin_name
            if spelling in referenced and spelling not in interface:
                builtin, type_name = builtins[builtin_name]
                interface[spelling] = _builtin_record(
                    spelling, builtin, type_name, kind
                )
    return modes


def _stage_identifiers(ast, stage):
    """Identifiers a stage's own functions, or any function outside a stage, name."""
    roots = [getattr(stage, "entry_point", None)]
    roots += list(getattr(stage, "local_functions", None) or [])
    roots += list(getattr(ast, "functions", None) or [])
    return {
        value.name
        for root in roots
        if root is not None
        for value in walk_ast_values(root)
        if isinstance(value, IdentifierNode)
    }


def plan_rust_tessellation_interface(generator, ast, stage_names) -> None:
    """Add the entry-parameter records of ``ast``'s tessellation interfaces to ``generator``.

    ``generator.rust_stage_values`` maps each interface value's name to its record (``node``, ``type_name``,
    ``kind`` and the ``attribute`` inside ``#[spirv(...)]``); ``generator.rust_tessellation_modes`` maps each
    tessellation stage name to the execution modes of its stage attribute.
    """
    generator.rust_tessellation_modes = {}
    stages = _tessellation_stages(ast)
    if not stages:
        return
    interface = {}
    for name in sorted(stages):
        other = stages.get(CONTROL) if name == EVALUATION else None
        generator.rust_tessellation_modes[name] = _plan_stage(
            generator, ast, name, stages[name], other, stage_names, interface
        )
    generator.rust_stage_values.update(interface)


def rust_tessellation_level(generator, params, info):
    """The two level arrays are per patch, even though their elements are scalars.

    rust-gpu has no Patch attribute. A control output is a reference to the
    interface variable, so decorate it directly. An evaluation input would be
    passed by value: decorating a borrow decorates the copy. Instead declare the
    Input variable and its decorations together, then load its complete value.
    """
    name = generator.rust_identifier(info["node"].name)
    if info["kind"] == STAGE_OUTPUT_KIND:
        params.append(generator.generate_rust_resource_parameter(info))
        return (
            'unsafe { asm!("OpDecorate {level} Patch", ' f"level = in(reg) {name}); }}"
        )
    builtin, size = (
        ("TessLevelOuter", 4)
        if info["attribute"] == "tess_level_outer"
        else ("TessLevelInner", 2)
    )
    return (
        f"let {name} = unsafe {{ let mut levels = [0.0f32; {size}]; "
        'asm!("%var = OpVariable typeof{ptr} Input", '
        f'"OpDecorate %var BuiltIn {builtin}", '
        '"OpDecorate %var Patch", "%value = OpLoad _ %var", '
        '"OpStore {ptr} %value", ptr = in(reg) &mut levels); levels };'
    )


def rust_tessellation_stage_attribute(generator, shader_type) -> str:
    modes = (getattr(generator, "rust_tessellation_modes", None) or {}).get(
        shader_type, []
    )
    arguments = f"({', '.join(modes)})" if modes else ""
    return f"#[spirv({shader_type}{arguments})]\n"


def refuse_rust_tessellation_entry(generator, func, param_list, return_type) -> None:
    """Refuse a tessellation entry point that still takes parameters or returns a value."""
    if param_list or generator.map_type(return_type) != "()":
        generator.refuse_lowering(
            f"stage: tessellation entry point '{func.name}' takes parameters or returns a value; rust-gpu output "
            "writes tessellation stages in GLSL's form (stage layouts, per-vertex arrays and gl_TessLevel*)"
        )


def generate_rust_tessellation_call(generator, name, args):
    """The ``OpControlBarrier`` of ``barrier()`` in a program with a tessellation control stage, else ``None``."""
    if name != "barrier" or args or generator.is_user_defined_function(name):
        return None
    stages = getattr(generator, "rust_gpu_program_stages", ()) or ()
    if CONTROL not in stages:
        return None
    if set(stages) & {"compute", "mesh", "task", "amplification", "object"}:
        return generator.refuse_lowering(
            "function: 'barrier' in a program with a tessellation control stage and a compute-like stage has no "
            "single rust-gpu barrier: the control stage cannot use the Workgroup memory scope",
            "()",
        )
    return (
        "spirv_std::arch::control_barrier::<{ spirv_std::memory::Scope::Workgroup as u32 }, "
        "{ spirv_std::memory::Scope::Invocation as u32 }, { spirv_std::memory::Semantics::NONE.bits() }>()"
    )
