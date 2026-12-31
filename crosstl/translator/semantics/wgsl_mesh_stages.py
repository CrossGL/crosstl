"""Mesh and task stages for WGSL, which has them in naga's extension ``wgpu_mesh_shader``.

CrossGL writes a mesh stage as HLSL's shader model 6.5 does: the entry point takes its output vertices, indices and
per-primitive values as ``out`` arrays, and ``SetMeshOutputCounts(v, p)`` sets the counts. (:mod:`.glsl_mesh_stages`
brings the GLSL form into this one.) naga reads the outputs from one ``workgroup`` variable that the entry point names::

    struct MeshOutput {
        @builtin(vertices) vertices: array<Vertex, 3>,
        @builtin(primitives) primitives: array<MeshPrimitive, 1>,
        @builtin(vertex_count) vertex_count: u32,
        @builtin(primitive_count) primitive_count: u32,
    };
    var<workgroup> mesh_output: MeshOutput;
    @mesh(mesh_output) @workgroup_size(1, 1, 1) @payload(payload)
    fn mesh_main() { mesh_output.vertices[0].position = ...; mesh_output.primitives[0].indices = ...; }

:func:`lower_wgsl_mesh_stages` declares that variable, gives the members of the two structures the locations the other
targets give them, the per-primitive ones after the per-vertex ones, and rewrites the accesses. The payload becomes a
``var<task_payload>``. ``DispatchMesh(x, y, z, payload)`` ends a task stage, whose result is the number of mesh
workgroups: ``@builtin(mesh_task_size) vec3<u32>``.

A layer or viewport index, an array or matrix member, an output that a helper function takes, and a dispatch inside a
helper function have no such form and are refused.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.stage_io_semantic_locations import allocate_locations, semantic_location
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import iter_structs
from .rewrite import clone, set_child
from .stage_varyings import (
    FreshNames,
    builtin,
    explicit_location,
    int_literal,
    is_system_value,
    literal_int,
    location_span,
    semantic,
    slots,
)
from .stage_varyings import stage_name as _stage_name
from .stage_varyings import stages as _stages

__all__ = [
    "MESH_OUTPUT",
    "TASK_PAYLOAD",
    "WgslMeshStageUnsupportedError",
    "lower_wgsl_mesh_stages",
]

_TARGETS = frozenset({"wgsl", "webgpu"})
_TASK_STAGES = frozenset({"task", "amplification", "object"})
# The annotations of a stage node that name its output variable and its payload variable.
MESH_OUTPUT = "wgsl_mesh_output"
TASK_PAYLOAD = "wgsl_task_payload"
_PAYLOAD_ROLES = frozenset({"mesh_payload", "payload"})
_PER_PRIMITIVE = frozenset({"perprimitive", "perprimitiveext", "perprimitivenv"})
_INDICES = {1: "point_index", 2: "line_indices", 3: "triangle_indices"}
_VERTEX_BUILTINS = {
    "gl_position": "position",
    "sv_position": "position",
    "gl_clipdistance": "clip_distances",
    "sv_clipdistance": "clip_distances",
}
_PRIMITIVE_BUILTINS = {
    "gl_primitiveid": "primitive_index",
    "sv_primitiveid": "primitive_index",
    "gl_cullprimitiveext": "cull_primitive",
    "sv_cullprimitive": "cull_primitive",
}


class WgslMeshStageUnsupportedError(TranslationDiagnostic):
    """A mesh or task stage construct that naga's ``wgpu_mesh_shader`` extension does not have."""

    def __init__(self, detail, *, reason):
        self.reason_code = reason
        self.missing_capabilities = (f"wgsl.mesh-stage.{reason}",)
        super().__init__(
            f"WGSL target cannot write {detail}",
            target="wgsl",
            code=f"{CODE_PREFIX}wgsl-mesh-stage-unsupported",
        )


def lower_wgsl_mesh_stages(program, target) -> int:
    """Rewrite the mesh and task stages of ``program`` into the form the WGSL generator writes; returns how many."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    changed = 0
    fragment_types = {
        getattr(parameter.param_type, "name", None)
        for stage in _stages(program)
        if _stage_name(stage) == "fragment"
        for parameter in getattr(stage.entry_point, "parameters", None) or []
    }
    locations, plain_structs = {}, []
    for stage in _stages(program):
        name = _stage_name(stage)
        entry = getattr(stage, "entry_point", None)
        if not isinstance(getattr(entry, "body", None), A.BlockNode):
            continue
        if name == "mesh":
            mesh = _MeshStage(program, stage, fragment_types)
            locations.update(mesh.run())
            plain_structs += mesh.plain_structs
        elif name in _TASK_STAGES:
            _lower_task(program, stage)
        else:
            continue
        changed += 1
    # Once every mesh stage has read them.
    for struct in plain_structs:
        for member in struct.members:
            member.attributes = []
    _mark_primitive_inputs(program, locations)
    return changed


def _identifier(name):
    return A.IdentifierNode(name)


def _attribute(name, *arguments):
    return A.AttributeNode(name, list(arguments))


def _builtin(name):
    return _attribute("builtin", _identifier(name))


def _names(node):
    return {str(item).lower() for item in getattr(node, "qualifiers", None) or []} | {
        str(getattr(item, "name", "")).lower()
        for item in getattr(node, "attributes", None) or []
    }


def _uint(expression):
    return A.FunctionCallNode(_identifier("uint"), [expression])


def _statement(target, value):
    return A.AssignmentNode(target, value)


def _declare(program, name, declared_type, qualifier):
    program.global_variables = [
        *(program.global_variables or []),
        A.VariableNode(name, declared_type, qualifiers=[qualifier]),
    ]


def _splice_statements(body, replacement):
    """Replace each statement for which ``replacement(statement)`` returns statements, in lists and as a lone body."""
    nodes = [node for _parent, _field, _key, node in slots(body)]
    for owner in [body, *nodes]:
        statements = getattr(owner, "statements", None)
        if not isinstance(statements, list):
            continue
        for index in reversed(range(len(statements))):
            found = replacement(statements[index])
            if found is not None:
                statements[index : index + 1] = found
    for parent, field, key, node in list(slots(body)):
        # The body of an ``if`` or loop without braces.
        if field != "statements" and isinstance(node, A.ExpressionStatementNode):
            found = replacement(node)
            if found is not None:
                set_child(parent, field, key, A.BlockNode(found))


def _replace_mesh_calls(entry, operation, statements):
    """Replace each statement that calls ``operation`` by those ``statements(arguments)`` returns."""

    def replacement(statement):
        expression = getattr(statement, "expression", statement)
        if isinstance(expression, A.MeshOpNode) and expression.operation == operation:
            return statements(expression.arguments)
        return None

    _splice_statements(entry.body, replacement)


def _refuse_helpers(program, stage, operation):
    """Refuse a function other than the entry point that calls ``operation``."""
    for function in [
        *(getattr(stage, "local_functions", None) or []),
        *(program.functions or []),
    ]:
        if function is stage.entry_point:
            continue
        for _parent, _field, _key, node in slots(getattr(function, "body", None)):
            if isinstance(node, A.MeshOpNode) and node.operation == operation:
                raise WgslMeshStageUnsupportedError(
                    f"{operation} in the helper function '{function.name}': the result of the entry point holds it",
                    reason="helper-call",
                )


def _payload_variable(program, stage, name, declared_type):
    """Declare the ``var<task_payload>`` called ``name`` for ``stage``."""
    _declare(program, name, declared_type, "task_payload")
    stage.annotations[TASK_PAYLOAD] = name


class _MeshStage:
    def __init__(self, program, stage, fragment_types):
        self.fragment_types = fragment_types
        self.locations = {}
        self.plain_structs = []
        self.program, self.stage, self.entry = program, stage, stage.entry_point
        self.fresh = FreshNames(program)
        self.structs = {struct.name: struct for struct in iter_structs(program)}
        self.roles = {}
        for parameter in self.entry.parameters or []:
            for role in ("vertices", "indices", "primitives"):
                if role in _names(parameter):
                    self.roles[role] = parameter

    def run(self):
        """Rewrite the stage; returns its ``{semantic: (location, one per primitive)}``."""
        for role in ("vertices", "indices"):
            if role not in self.roles:
                raise WgslMeshStageUnsupportedError(
                    f"the mesh stage '{self.entry.name}' without output {role}",
                    reason=f"no-{role}",
                )
        _refuse_helpers(self.program, self.stage, "SetMeshOutputCounts")
        vertices, vertex = self.elements("vertices")
        primitives, _index_type = self.elements("indices")
        occupied = self.locate(vertex, (), _VERTEX_BUILTINS)
        per_primitive = None
        if "primitives" in self.roles:
            count, per_primitive = self.elements("primitives")
            primitives = max(primitives, count)
            self.locate(per_primitive, occupied, _PRIMITIVE_BUILTINS, primitive=True)
        self.per_primitive = per_primitive
        self.index_member = "indices"
        taken = {
            member.name for member in getattr(per_primitive, "members", None) or []
        }
        while self.index_member in taken:
            self.index_member += "_"
        self.output = self.fresh("mesh_output")
        self.declare_output(vertices, vertex, primitives)
        self.stage.annotations[MESH_OUTPUT] = self.output
        self.take_payload()
        _replace_mesh_calls(self.entry, "SetMeshOutputCounts", self.counts)
        self.rewrite_whole_primitives()
        self.rewrite_names()
        outputs = {id(parameter) for parameter in self.roles.values()}
        self.entry.parameters = [
            parameter
            for parameter in self.entry.parameters
            if id(parameter) not in outputs
        ]
        # Naga uses the lane index both to initialize the workgroup output and
        # to export the mesh. Give both paths the same input. Otherwise each
        # can introduce its own LocalInvocationIndex in the SPIR-V interface.
        if not any(
            _names(parameter)
            & {"sv_groupindex", "gl_localinvocationindex", "local_invocation_index"}
            for parameter in self.entry.parameters
        ):
            self.entry.parameters.append(
                A.ParameterNode(
                    self.fresh("mesh_index"),
                    A.PrimitiveType("uint"),
                    attributes=[_attribute("SV_GroupIndex")],
                )
            )
        return self.locations

    def elements(self, role):
        """The number of elements of the output array ``role`` and its structure (or index type)."""
        parameter = self.roles[role]
        array = parameter.param_type
        size = literal_int(array.size) if isinstance(array, A.ArrayType) else None
        if size is None:
            raise WgslMeshStageUnsupportedError(
                f"the mesh output '{parameter.name}', which is no array of a literal size",
                reason="output-size",
            )
        if role == "indices":
            return size, array.element_type
        struct = self.structs.get(getattr(array.element_type, "name", None))
        if struct is None:
            raise WgslMeshStageUnsupportedError(
                f"the mesh output '{parameter.name}', whose elements are no structures",
                reason="output-type",
            )
        return size, struct

    def locate(self, struct, occupied, builtins, primitive=False):
        """Give the members of ``struct`` their WGSL attributes; returns the locations they take."""
        users = []
        for member in struct.members:
            context = f"the mesh output member '{struct.name}.{member.name}'"
            if "builtin" in _names(member):
                # Another mesh stage of the program has the same structure.
                continue
            key = (builtin(member) or semantic(member) or "").lower()
            if key in builtins:
                member.attributes = [_builtin(builtins[key])]
                continue
            if builtin(member) is not None or is_system_value(member):
                raise WgslMeshStageUnsupportedError(
                    f"{context}: naga's mesh outputs have no built-in value for {semantic(member)}",
                    reason="output-builtin",
                )
            if isinstance(member.member_type, (A.ArrayType, A.MatrixType)):
                raise WgslMeshStageUnsupportedError(
                    f"{context}, which is an array or a matrix: an output is a scalar or a vector",
                    reason="output-member-type",
                )
            fixed = explicit_location(member)
            if fixed is None:
                fixed = semantic_location(semantic(member))
            users.append((member, fixed))
        locations = allocate_locations(
            [(fixed, location_span(member.member_type)) for member, fixed in users],
            occupied,
        )
        for (member, _fixed), location in zip(users, locations):
            if semantic(member) is not None:
                self.locations[_semantic_key(member)] = (location, primitive)
            member.attributes = [
                attribute
                for attribute in member.attributes or []
                if str(attribute.name).lower() not in {"location", *_PER_PRIMITIVE}
                and str(attribute.name) != semantic(member)
            ]
            member.attributes.insert(0, _attribute("location", int_literal(location)))
            if primitive and "per_primitive" not in _names(member):
                member.attributes.insert(0, _attribute("per_primitive"))
        return set(occupied) | set(locations)

    def declare_output(self, vertices, vertex, primitives):
        lanes = getattr(self.roles["indices"].param_type.element_type, "size", 1)
        index_type = self.roles["indices"].param_type.element_type
        members = [
            A.StructMemberNode(
                self.index_member,
                clone(index_type),
                attributes=[_builtin(_INDICES[lanes if isinstance(lanes, int) else 1])],
            )
        ]
        if self.per_primitive is not None:
            members += [clone(member) for member in self.per_primitive.members]
            if self.per_primitive.name not in self.fragment_types:
                # The structure of the source stays the type of whole values.
                self.plain_structs.append(self.per_primitive)
        primitive = A.StructNode(self.fresh("MeshPrimitiveOutput"), members)
        uint = A.PrimitiveType("uint")

        def member(name, declared_type):
            return A.StructMemberNode(name, declared_type, attributes=[_builtin(name)])

        output = A.StructNode(
            self.fresh("MeshOutput"),
            [
                member(
                    "vertices",
                    A.ArrayType(A.NamedType(vertex.name), int_literal(vertices)),
                ),
                member(
                    "primitives",
                    A.ArrayType(A.NamedType(primitive.name), int_literal(primitives)),
                ),
                member("vertex_count", uint),
                member("primitive_count", clone(uint)),
            ],
        )
        self.program.structs = [*(self.program.structs or []), primitive, output]
        _declare(self.program, self.output, A.NamedType(output.name), "groupshared")

    def member(self, name):
        return A.MemberAccessNode(_identifier(self.output), name)

    def counts(self, arguments):
        vertices, primitives = arguments
        return [
            _statement(self.member("vertex_count"), _uint(vertices)),
            _statement(self.member("primitive_count"), _uint(primitives)),
        ]

    def take_payload(self):
        for parameter in list(self.entry.parameters):
            if not _names(parameter) & _PAYLOAD_ROLES:
                continue
            name = self.fresh(parameter.name)
            _payload_variable(self.program, self.stage, name, parameter.param_type)
            self.rename(parameter.name, lambda name=name: _identifier(name))
            self.entry.parameters.remove(parameter)

    def rename(self, name, replacement):
        for parent, field, key, node in list(slots(self.entry.body)):
            if isinstance(node, A.IdentifierNode) and node.name == name:
                if field == "function":
                    continue
                set_child(parent, field, key, replacement())

    def rewrite_whole_primitives(self):
        """Write ``prims[i] = value`` one member at a time, since the output's structure also holds the indices."""
        parameter = self.roles.get("primitives")
        if parameter is None:
            return

        def replacement(statement):
            node = getattr(statement, "expression", statement)
            place = getattr(node, "target", None)
            if not (
                isinstance(node, A.AssignmentNode)
                and isinstance(place, A.ArrayAccessNode)
                and isinstance(place.array_expr, A.IdentifierNode)
                and place.array_expr.name == parameter.name
            ):
                return None
            return self.copy_primitive(parameter.name, place.index_expr, node.value)

        _splice_statements(self.entry.body, replacement)

    def copy_primitive(self, array, index_expression, expression):
        value, index = self.fresh("primitive_value"), self.fresh("primitive_index")
        statements = [
            A.VariableNode(
                value, A.NamedType(self.per_primitive.name), initial_value=expression
            ),
            A.VariableNode(
                index, A.PrimitiveType("uint"), initial_value=_uint(index_expression)
            ),
        ]
        for member in self.per_primitive.members:
            element = A.ArrayAccessNode(_identifier(array), _identifier(index))
            statements.append(
                _statement(
                    A.MemberAccessNode(element, member.name),
                    A.MemberAccessNode(_identifier(value), member.name),
                )
            )
        return statements

    def rewrite_names(self):
        """Point every access of an output array at the member of the output variable that holds it."""
        for role, parameter in self.roles.items():
            member = "vertices" if role == "vertices" else "primitives"
            for parent, field, key, node in list(slots(self.entry.body)):
                if (
                    not isinstance(node, A.IdentifierNode)
                    or node.name != parameter.name
                ):
                    continue
                if not isinstance(parent, A.ArrayAccessNode) or field != "array_expr":
                    raise WgslMeshStageUnsupportedError(
                        f"the mesh output array '{parameter.name}' used as a whole",
                        reason="whole-output",
                    )
                set_child(parent, field, key, self.member(member))
                if role == "indices":
                    parent.annotations["wgsl_mesh_indices"] = True
        for parent, field, key, node in list(slots(self.entry.body)):
            if isinstance(node, A.ArrayAccessNode) and node.annotations.pop(
                "wgsl_mesh_indices", False
            ):
                set_child(
                    parent, field, key, A.MemberAccessNode(node, self.index_member)
                )


def _lower_task(program, stage):
    entry = stage.entry_point
    fresh = FreshNames(program)
    _refuse_helpers(program, stage, "DispatchMesh")
    variables = {
        variable.name: variable
        for owner in (program, stage)
        for variable in (
            getattr(
                owner,
                "global_variables" if owner is program else "local_variables",
                None,
            )
            or []
        )
    }
    shared = next(
        (
            name
            for name, variable in variables.items()
            if _names(variable) & {"taskpayloadsharedext", "taskpayloadsharednv"}
        ),
        None,
    )
    declared = {
        node.name: node.var_type
        for _parent, _field, _key, node in slots(entry.body)
        if isinstance(node, A.VariableNode)
    }
    declared.update({name: item.var_type for name, item in variables.items()})
    if shared is not None:
        variables[shared].qualifiers = ["task_payload"]
        variables[shared].attributes = []
        stage.annotations[TASK_PAYLOAD] = shared

    def dispatch(arguments):
        statements = []
        if len(arguments) == 4:
            payload = arguments[3]
            name = getattr(payload, "name", None)
            if not isinstance(payload, A.IdentifierNode) or name not in declared:
                raise WgslMeshStageUnsupportedError(
                    "a mesh payload that is no variable", reason="payload-value"
                )
            if TASK_PAYLOAD not in stage.annotations:
                _payload_variable(
                    program, stage, fresh("mesh_payload"), clone(declared[name])
                )
            if stage.annotations[TASK_PAYLOAD] != name:
                statements.append(
                    _statement(_identifier(stage.annotations[TASK_PAYLOAD]), payload)
                )
        size = A.FunctionCallNode(
            _identifier("uvec3"), [_uint(argument) for argument in arguments[:3]]
        )
        return [*statements, A.ReturnNode(size)]

    # The result of an invocation that dispatches nothing. A ``return`` of the source has none either.
    def nothing():
        return A.ReturnNode(
            A.FunctionCallNode(
                _identifier("uvec3"), [A.LiteralNode(0, A.PrimitiveType("uint"))]
            )
        )

    for parent, field, key, node in list(slots(entry.body)):
        if isinstance(node, A.ReturnNode) and node.value is None:
            set_child(parent, field, key, nothing())
    _replace_mesh_calls(entry, "DispatchMesh", dispatch)
    if TASK_PAYLOAD not in stage.annotations:
        # naga wants a payload of every task stage.
        _payload_variable(
            program, stage, fresh("mesh_payload"), A.PrimitiveType("uint")
        )
    statements = entry.body.statements
    if not statements or not isinstance(statements[-1], A.ReturnNode):
        statements.append(nothing())
    entry.return_type = A.VectorType(A.PrimitiveType("uint"), 3)


def _semantic_key(declaration):
    """The semantic of ``declaration`` as HLSL links it: without case, and with index 0 where it names none."""
    name = str(semantic(declaration) or "").lower()
    return name if name[-1:].isdigit() else f"{name}0"


def _mark_primitive_inputs(program, locations):
    """Declare the fragment inputs that carry one value per primitive ``@per_primitive``.

    GLSL marks them. HLSL links an input by the semantic the mesh stage gives it, whose location is in ``locations``.
    """
    structs = {struct.name: struct for struct in iter_structs(program)}
    for stage in _stages(program):
        if _stage_name(stage) != "fragment":
            continue
        for parameter in getattr(stage.entry_point, "parameters", None) or []:
            struct = structs.get(getattr(parameter.param_type, "name", None))
            for declaration in [parameter] if struct is None else struct.members or []:
                location, per_primitive = locations.get(
                    _semantic_key(declaration), (None, False)
                )
                if location is not None and explicit_location(declaration) is None:
                    declaration.attributes = [
                        attribute
                        for attribute in declaration.attributes
                        if attribute.name != semantic(declaration)
                    ]
                    declaration.attributes.append(
                        _attribute("location", int_literal(location))
                    )
                else:
                    # A structure that both stages take has the mark already.
                    location = explicit_location(declaration)
                    marked = "per_primitive" in _names(declaration)
                    per_primitive = (
                        not marked and (location, True) in locations.values()
                    )
                if per_primitive:
                    declaration.attributes.append(_attribute("perprimitiveEXT"))
                if _names(declaration) & _PER_PRIMITIVE:
                    declaration.attributes = [
                        attribute
                        for attribute in declaration.attributes or []
                        if str(attribute.name).lower() not in _PER_PRIMITIVE
                    ]
                    declaration.attributes.append(_attribute("per_primitive"))
