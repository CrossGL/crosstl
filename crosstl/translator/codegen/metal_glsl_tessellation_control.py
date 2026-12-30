"""Metal compute kernels for tessellation control stages in the GLSL form.

GLSL runs a tessellation control stage once per output control point of a patch, ``layout(vertices = N) out``. The N
invocations run together: each writes its own element of the per-vertex outputs, any of them may write the per-patch
outputs and the tessellation levels, and after ``barrier()`` each may read what the others wrote (GLSL 4.60 sections
2.1.2, 4.3.6 and 8.16)::

    in vec4 inPosition @location(0)[];
    out vec4 outPosition @location(0)[];
    patch out vec4 extra @location(1);
    tessellation_control {
        layout(vertices = 3) out;
        void main() {
            outPosition[gl_InvocationID] = inPosition[gl_InvocationID];
            barrier();
            gl_TessLevelOuter[gl_InvocationID] = distance(outPosition[0], outPosition[1]);
            if (gl_InvocationID == 0) { gl_TessLevelInner[0] = 4.0; extra = outPosition[2]; }
        }
    }

A threadgroup is the same thing in a Metal compute kernel, so the stage becomes one with N threads per threadgroup and
**one threadgroup per patch**: ``gl_PrimitiveID`` is the threadgroup's index and ``gl_InvocationID`` the thread's index in
it. Its buffers have the names and the meaning that a hull shader's have (:mod:`.metal_tessellation_control`):

* ``<entry>_input_points[patch * M + i]`` holds the per-vertex inputs of point ``i``, which the host fills with what the
  vertex stage computes: a member for each input, by location, then ``gl_PointSize`` and ``gl_Position`` when the
  stage reads them;
* ``<entry>_output_points[patch * N + i]`` holds the per-vertex outputs in the same way, for the post-tessellation
  vertex function's control points;
* ``<entry>_patch_data[patch]`` holds the ``patch out`` variables and blocks;
* ``<entry>_tessellation_factors[patch]`` is Metal's own factor record.

The per-patch outputs and the levels are threadgroup variables while the invocations run, and the first thread copies them
to the buffers after a last barrier. ``main`` becomes the helper ``<entry>_invocation``, so its ``return`` still
reaches that copy. A ``barrier()`` orders the output points too, which lie in device memory.

M is the number of points of an input patch. GLSL leaves it to the draw and sizes the input arrays as
``gl_MaxPatchVertices``, so M is the specialization constant ``<entry>_PatchVertices``, N unless the host sets it, which
``gl_PatchVerticesIn`` reads as well. An input array of fewer than 32 points, as DXC writes an ``InputPatch``, gives M.

The domain, which GLSL declares in the evaluation stage, chooses the factor record. It is the control entry's
``@domain``, else the one the program's evaluation stage declares, else the one whose levels the stage writes. Isolines and
points have no Metal form and are refused with :class:`MetalTessellationControlError`, as are per-vertex variables that
are used other than by element.
"""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from ..semantics.hub_types import call_name
from ..semantics.rewrite import child_slots, get_child, set_child
from ..semantics.stage_varyings import (
    FreshNames,
    call_statement,
    explicit_location,
    int_literal,
    literal_int,
    slots,
    stages,
)
from ..stage_utils import normalize_stage_name
from .hlsl_glsl_tessellation import (
    _direction,
    stage_modes,
    written_domain,
)
from .hlsl_glsl_tessellation_helpers import (
    identifier_names,
    pass_stage_values,
    separate_shadowing_names,
)
from .metal_glsl_stage_interface import (
    StageFunctions,
    builtin_name,
    plain_structure_names,
    take_stage_interface,
)
from .metal_post_tessellation import _literal_int
from .metal_tessellation_factors import (
    CONTROL_POINTS_ANNOTATION,
    FACTOR_COUNTS,
    FACTOR_STRUCTS,
    MAX_PATCH_POINTS,
    PATCH_TYPES,
    MetalTessellationControlError,
    compute_stage,
    factor_structs,
)
from .specialization_constants import declares_specialization_id

__all__ = ["lower_glsl_tessellation_control"]

_CONTROL, _EVALUATION = "tessellation_control", "tessellation_evaluation"
_OUTER, _INNER = "gl_TessLevelOuter", "gl_TessLevelInner"
# GLSL's sizes of the level arrays, in every domain (GLSL 4.60 section 7.1.3).
_LEVEL_SIZES = {_OUTER: 4, _INNER: 2}
_POINT_BUILTINS = {
    "gl_PointSize": A.PrimitiveType("float"),
    "gl_Position": A.VectorType(A.PrimitiveType("float"), 4),
}
_POINT_ARRAYS = {"gl_in": "input", "gl_out": "output"}
_INVOCATION, _PRIMITIVE, _VERTICES = (
    "gl_InvocationID",
    "gl_PrimitiveID",
    "gl_PatchVerticesIn",
)
_BUILTINS = frozenset(
    {*_POINT_ARRAYS, *_LEVEL_SIZES, _INVOCATION, _PRIMITIVE, _VERTICES}
)
_KNOWN_ATTRIBUTES = frozenset(
    {"domain", "partitioning", "outputtopology", "maxtessfactor", "stage_entry"}
)
_WINDINGS = frozenset({None, "triangle_cw", "triangle_ccw"})


def _uint(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _call(name, *arguments):
    return A.FunctionCallNode(A.IdentifierNode(name), list(arguments))


def _store(target, value):
    return A.ExpressionStatementNode(A.AssignmentNode(target, value))


def _element(name, index):
    return A.ArrayAccessNode(A.IdentifierNode(name), index)


def _first(name):
    return A.MemberAccessNode(A.IdentifierNode(name), "x")


def _members(variables):
    """Members for ``(location, name, type)`` each, by location where every one has it, else as they are declared."""
    if all(location is not None for location, _name, _type in variables):
        variables = sorted(variables, key=lambda variable: variable[0])
    return [
        A.StructMemberNode(name, deepcopy(value_type))
        for _location, name, value_type in variables
    ]


class _Points:
    """The per-vertex variables of one direction and the record of a control point that holds them."""

    def __init__(self, buffer, struct):
        self.buffer = buffer
        self.struct = struct
        self.members = []
        self.sources = {}
        self.builtins = {}

    def add(self, name, element_type, location):
        self.sources[name] = name
        self.members.append((location, name, element_type))

    def declared_members(self):
        """The record's members: the variables, then the built-in values."""
        return _members(self.members) + [
            A.StructMemberNode(name, deepcopy(self.builtins[name]))
            for name in sorted(self.builtins)
        ]


class _ControlLowering:
    """Rewrites one GLSL-form tessellation control stage into a compute stage."""

    def __init__(self, ast, stage):
        self.ast = ast
        self.stage = stage
        self.entry = stage.entry_point
        self.name = self.entry.name
        self.fresh = FreshNames(ast)
        self.modes = stage_modes(stage)
        self.patch_values, self.patch_members = {}, []
        self.values = {}

    def refuse(self, reason):
        raise MetalTessellationControlError(self.name, reason)

    # What the stage declares.

    def output_count(self):
        count = self.modes.get("vertices") or self.modes.get("outputcontrolpoints")
        if not isinstance(count, int) or not 0 < count <= MAX_PATCH_POINTS:
            self.refuse("its layout(vertices = N) out does not give 1 to 32 points")
        return count

    def patch_type(self):
        for attribute in self.entry.attributes or []:
            if str(attribute.name).lower() not in _KNOWN_ATTRIBUTES:
                self.refuse(
                    f"Metal has no counterpart of its @{attribute.name} attribute"
                )
        evaluation = {}
        for stage in stages(self.ast):
            if normalize_stage_name(stage.stage) == _EVALUATION:
                evaluation = stage_modes(stage)
        for modes in (self.modes, evaluation):
            if modes.get("point_mode") or modes.get("outputtopology") not in _WINDINGS:
                self.refuse("Metal tessellates a patch into triangles only")
        if self.modes["unknown"]:
            self.refuse(
                f"its layout entry '{self.modes['unknown'][0]}' has no Metal form"
            )
        domain = self.modes.get("domain") or evaluation.get("domain")
        if domain is None:
            uses = (use for body in self.bodies for use in slots(body))
            levels = {
                name: builtin
                for name, builtin in [
                    *zip(_LEVEL_SIZES, _LEVEL_SIZES),
                    *self.values.items(),
                ]
                if builtin in _LEVEL_SIZES
            }
            domain = written_domain(uses, self.count, self.refuse, levels)
        if domain not in PATCH_TYPES:
            self.refuse(
                f"Metal tessellates only triangle and quad patches, not the '{domain}' domain"
            )
        return PATCH_TYPES[domain]

    def add(self, variable, direction, patch):
        name, variable_type = variable.name, variable.var_type
        builtin = builtin_name(variable)
        if builtin in _BUILTINS:
            self.values[name] = builtin
            return
        if builtin is not None and builtin not in _POINT_BUILTINS:
            if name in self.used:
                self.refuse(f"a Metal compute kernel has no {builtin}")
            return
        if patch:
            if direction == "input":
                self.refuse(
                    f"it reads the patch input '{name}', and a control stage has none"
                )
            self.patch_values[name] = variable_type
            self.patch_members.append(
                (explicit_location(variable), name, variable_type)
            )
            return
        if not isinstance(variable_type, A.ArrayType):
            self.refuse(
                f"its per-vertex {direction} '{name}' is not an array of the patch's points"
            )
        points = self.points[direction]
        if builtin is not None:
            points.builtins[builtin] = _POINT_BUILTINS[builtin]
            points.sources[name] = builtin
        else:
            points.add(name, variable_type.element_type, explicit_location(variable))
        size = literal_int(variable_type.size)
        if direction == "input" and size is not None:
            self.input_sizes.add(size)

    # Its body.

    def meaning(self, name):
        """The built-in that the stage's variable ``name`` stands for, or the name itself."""
        if name in self.values:
            return self.values[name]
        return name

    def values_of(self, name):
        """The expression that replaces the built-in or per-patch variable ``name``, else None."""
        builtin = self.meaning(name)
        if builtin in _LEVEL_SIZES:
            return A.IdentifierNode(self.names[builtin])
        if builtin == _INVOCATION:
            return A.IdentifierNode(self.invocation)
        if builtin == _PRIMITIVE:
            return _call("int", A.IdentifierNode(self.patch))
        if builtin == _VERTICES:
            return _call("int", self.input_points_per_patch())
        if name in self.patch_values:
            return A.IdentifierNode(self.names[name])
        return None

    def input_points_per_patch(self):
        """M, as an unsigned expression."""
        if self.input_count is not None:
            return _uint(self.input_count)
        if self.vertices is None:
            self.vertices = self.fresh(f"{self.name}_PatchVertices")
        return A.IdentifierNode(self.vertices)

    def point(self, direction, index):
        """The control point ``index`` of the thread's own patch in the buffer of ``direction``."""
        count = (
            _uint(self.count)
            if direction == "output"
            else self.input_points_per_patch()
        )
        literal = literal_int(index)
        if literal is not None:
            index = _uint(literal)
        else:
            index = _call("uint", self.rewrite(index))
        start = A.BinaryOpNode(A.IdentifierNode(self.patch), "*", count)
        return _element(
            self.points[direction].buffer, A.BinaryOpNode(start, "+", index)
        )

    def per_vertex(self, name):
        """The direction of the per-vertex variable ``name``, else None."""
        for direction, points in self.points.items():
            if name in points.sources:
                return direction
        return _POINT_ARRAYS.get(self.meaning(name))

    def rewrite(self, node):
        replacement = self.replacement(node)
        if replacement is not None:
            return replacement
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            new = self.rewrite(child)
            if new is not child:
                set_child(node, field, key, new)
        return node

    def replacement(self, node):
        if isinstance(node, A.MemberAccessNode):
            array = node.object_expr
            if (
                isinstance(array, A.ArrayAccessNode)
                and isinstance(array.array_expr, A.IdentifierNode)
                and self.meaning(array.array_expr.name) in _POINT_ARRAYS
            ):
                direction = self.per_vertex(array.array_expr.name)
                if node.member not in _POINT_BUILTINS:
                    self.refuse(
                        f"it uses {array.array_expr.name}[].{node.member}, which a Metal control point does "
                        "not carry"
                    )
                self.points[direction].builtins[node.member] = _POINT_BUILTINS[
                    node.member
                ]
                return A.MemberAccessNode(
                    self.point(direction, array.index_expr), node.member
                )
        elif isinstance(node, A.ArrayAccessNode):
            array = node.array_expr
            if isinstance(array, A.IdentifierNode):
                direction = self.per_vertex(array.name)
                if direction and array.name in self.points[direction].sources:
                    return A.MemberAccessNode(
                        self.point(direction, node.index_expr),
                        self.points[direction].sources[array.name],
                    )
        elif isinstance(node, A.FunctionCallNode):
            return self.call_replacement(node)
        elif isinstance(node, A.IdentifierNode):
            if self.per_vertex(node.name):
                self.refuse(
                    f"it uses the per-vertex variable '{node.name}' other than by element"
                )
            return self.values_of(node.name)
        return None

    def call_replacement(self, node):
        """``array.length()`` as GLSL sizes a per-vertex array; other calls keep their function's name."""
        function = node.function
        if isinstance(function, A.MemberAccessNode) and function.member == "length":
            array = function.object_expr
            direction = (
                self.per_vertex(array.name)
                if isinstance(array, A.IdentifierNode)
                else None
            )
            if direction == "output":
                return int_literal(self.count)
            if direction == "input":
                return int_literal(self.input_count or MAX_PATCH_POINTS)
        if isinstance(function, A.IdentifierNode):
            node.arguments = [self.rewrite(argument) for argument in node.arguments]
            return node
        return None

    def order_points_at_barriers(self):
        """Put a device memory barrier before each ``barrier()``, which orders the output points for GLSL."""
        for body in self.bodies:
            for node in list(body.walk()):
                if not isinstance(node, A.BlockNode):
                    continue
                statements = []
                for statement in node.statements or []:
                    call = getattr(statement, "expression", None)
                    if (
                        isinstance(call, A.FunctionCallNode)
                        and call_name(call) == "barrier"
                    ):
                        statements.append(call_statement("memoryBarrierBuffer"))
                    statements.append(statement)
                node.statements = statements

    # The kernel.

    def factor_stores(self, patch_type, factors):
        record = _element(factors, A.IdentifierNode(self.patch))
        edges, insides = FACTOR_COUNTS[patch_type]

        def level(name, index):
            return _call("half", _element(self.names[name], int_literal(index)))

        stores = [
            _store(
                A.ArrayAccessNode(
                    A.MemberAccessNode(deepcopy(record), "edgeTessellationFactor"),
                    int_literal(index),
                ),
                level(_OUTER, index),
            )
            for index in range(edges)
        ]
        inside = A.MemberAccessNode(record, "insideTessellationFactor")
        if insides is None:
            return stores + [_store(inside, level(_INNER, 0))]
        return stores + [
            _store(
                A.ArrayAccessNode(deepcopy(inside), int_literal(index)),
                level(_INNER, index),
            )
            for index in range(insides)
        ]

    def specialization(self):
        """The host's constant for the number of input points, with an id that no other constant has."""
        used = [
            _literal_int(argument)
            for node in [
                *(getattr(self.ast, "constants", None) or []),
                *(self.ast.global_variables or []),
            ]
            if declares_specialization_id(node)
            for attribute in node.attributes or []
            for argument in attribute.arguments or []
        ]
        identifier = max([-1, *(value for value in used if value is not None)]) + 1
        return A.ConstantNode(
            self.vertices,
            A.PrimitiveType("uint"),
            _uint(self.count),
            attributes=[A.AttributeNode("constant_id", [int_literal(identifier)])],
        )

    def run(self):
        """Return the compute stage and the names of the structures that lose their interface."""
        functions = StageFunctions(self.ast, self.stage)
        reached = functions.own
        self.bodies = [function.body for function in reached]
        declared = {
            variable.name
            for variable in [
                *(self.stage.local_variables or []),
                *(self.ast.global_variables or []),
            ]
            if _direction(variable)
        }
        separate_shadowing_names(reached, declared | _BUILTINS, self.fresh.names)
        self.used = identifier_names(*self.bodies)
        self.count = self.output_count()
        self.points = {
            direction: _Points(
                self.fresh(f"{self.name}_{direction}_points"),
                self.fresh(f"{self.name}_{direction.capitalize()}Point"),
            )
            for direction in ("input", "output")
        }
        self.input_sizes, self.vertices = set(), None
        for variable, direction, patch in take_stage_interface(
            functions, "output", self.refuse
        ):
            self.add(variable, direction, patch)
        patch_type = self.patch_type()
        sizes = {size for size in self.input_sizes if 0 < size < MAX_PATCH_POINTS}
        self.input_count = sizes.pop() if len(sizes) == 1 else None
        self.names = {
            _OUTER: self.fresh(f"{self.name}_edge_levels"),
            _INNER: self.fresh(f"{self.name}_inside_levels"),
            **{name: self.fresh(f"{self.name}_{name}") for name in self.patch_values},
        }
        self.patch = self.fresh(f"{self.name}_patch")
        self.invocation = self.fresh(f"{self.name}_point")
        interface = {*_BUILTINS, *self.values, *self.patch_values}
        interface.update(*(points.sources for points in self.points.values()))
        functions.refuse_shared(interface, self.refuse)
        self.order_points_at_barriers()
        for function in reached:
            function.body = self.rewrite(function.body)
        return self.kernel(patch_type, reached)

    def kernel(self, patch_type, reached):
        shared = [
            A.VariableNode(
                self.names[level],
                A.ArrayType(A.PrimitiveType("float"), int_literal(size)),
                qualifiers=["shared"],
            )
            for level, size in _LEVEL_SIZES.items()
        ] + [
            A.VariableNode(
                self.names[name], deepcopy(value_type), qualifiers=["shared"]
            )
            for name, value_type in self.patch_values.items()
        ]
        structs, buffers = [], []
        for points in self.points.values():
            members = points.declared_members()
            if members:
                structs.append(A.StructNode(points.struct, members))
                buffers.append((points.buffer, points.struct))
        stores = []
        if self.patch_values:
            members = _members(self.patch_members)
            record = A.StructNode(self.fresh(f"{self.name}_PatchData"), members)
            data = self.fresh(f"{self.name}_patch_data")
            structs.append(record)
            buffers.append((data, record.name))
            stores += [
                _store(
                    A.MemberAccessNode(
                        _element(data, A.IdentifierNode(self.patch)), member.name
                    ),
                    A.IdentifierNode(self.names[member.name]),
                )
                for member in members
            ]
        factors = self.fresh(f"{self.name}_tessellation_factors")
        factor_struct = FACTOR_STRUCTS[patch_type]
        buffers.append((factors, factor_struct))
        structs += factor_structs(self.ast, factor_struct, self.refuse)
        stores += self.factor_stores(patch_type, factors)
        helper = self.entry
        helper.name = self.fresh(f"{self.name}_invocation")
        helper.attributes, helper.qualifiers = [], []
        helper.preserve_stage_entry_name = False
        parameters = [
            A.ParameterNode(self.patch, A.PrimitiveType("uint")),
            A.ParameterNode(self.invocation, A.PrimitiveType("int")),
        ]
        pass_stage_values(helper, reached[1:], parameters)
        helper.parameters = parameters
        body = [
            A.VariableNode(
                self.patch, A.PrimitiveType("uint"), _first("gl_WorkGroupID")
            ),
            A.VariableNode(
                self.invocation,
                A.PrimitiveType("int"),
                _call("int", _first("gl_LocalInvocationID")),
            ),
            call_statement(
                helper.name,
                [A.IdentifierNode(self.patch), A.IdentifierNode(self.invocation)],
            ),
            call_statement("memoryBarrierBuffer"),
            call_statement("barrier"),
            A.IfNode(
                A.BinaryOpNode(A.IdentifierNode(self.invocation), "==", int_literal(0)),
                A.BlockNode(stores),
            ),
        ]
        if self.vertices is not None:
            self.ast.constants = [
                *(getattr(self.ast, "constants", None) or []),
                self.specialization(),
            ]
        variables = [
            *(
                A.VariableNode(
                    name, A.PointerType(A.NamedType(struct)), qualifiers=["buffer"]
                )
                for name, struct in buffers
            ),
            *(self.stage.local_variables or []),
        ]
        self.ast.global_variables = [*(self.ast.global_variables or []), *shared]
        self.ast.functions = [
            *(self.ast.functions or []),
            *(self.stage.local_functions or []),
            helper,
        ]
        self.ast.structs = [
            *(self.ast.structs or []),
            *(getattr(self.stage, "local_structs", None) or []),
            *structs,
        ]
        stage = compute_stage(self.name, body, variables, self.stage, self.count)
        for node in (stage, self.ast):
            node.add_annotation(CONTROL_POINTS_ANNOTATION, self.count)
        return stage, plain_structure_names(self.ast, structs)


def lower_glsl_tessellation_control(ast, stage):
    """Return the compute stage for the GLSL-form control ``stage`` of ``ast``, which is changed in place."""
    return _ControlLowering(ast, stage).run()
