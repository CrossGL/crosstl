"""Metal ``[[mesh]]`` functions imported as CrossGL mesh stages.

A Metal mesh function writes its geometry through a parameter of type ``metal::mesh<V, P, NV, NP, topology>``: it
stores vertex ``i`` with ``set_vertex(i, v)``, primitive ``i`` with ``set_primitive(i, p)``, one 8-bit vertex index
with ``set_index(i, value)`` and the number of primitives with ``set_primitive_count(n)``. A mesh function may also
read the object stage's payload through an ``object_data`` reference marked ``[[payload]]``. The importer used to
print such a function verbatim, as a plain helper that still called those methods, so no target received a mesh
stage.

CrossGL declares a mesh stage's outputs as ``@vertices``, ``@primitives`` and ``@indices`` out arrays and sizes them
with ``SetMeshOutputCounts(vertices, primitives)``, the HLSL form, which HLSL, GLSL, SPIR-V and Metal all lower. The
importer writes each Metal method in that form where it stands:

* ``set_vertex(i, v)`` and ``set_primitive(i, p)`` store into the vertex and primitive arrays.
* ``set_primitive_count(n)`` becomes ``SetMeshOutputCounts(NV, n)``. Metal leaves the vertex count implicit, so the
  declared maximum ``NV`` is used; vertices that no index names are never rasterized.
* ``set_index(i, value)`` stores into one component of a primitive's index vector, ``indices[i / 3][i % 3]``, and
  ``set_indices`` into two or four. Point meshes have one index per primitive.
* A function that takes the mesh object takes the three arrays.

Metal lets any invocation call these methods in any order. The other targets do not, so
:func:`crosstl.translator.semantics.mesh_output_order.order_mesh_outputs` puts the counts first and joins the indices of
a primitive. A mesh function that never calls ``set_primitive_count``, other uses of the mesh object and a mesh type
whose arguments are not constant are refused through :meth:`refuse_import`.

A Metal ``[[object]]`` function becomes a CrossGL task stage. Its ``object_data`` payload reference is threadgroup
memory that every invocation of the group shares, so it becomes a ``groupshared`` local of the payload type, the
form ``DispatchMesh`` takes. The function sizes the mesh grid by calling ``set_threadgroups_per_grid`` on its
``mesh_grid_properties`` parameter from any invocation; the importer keeps that size in a ``groupshared uvec3``
that invocation 0 sets to zero first (no call launches no mesh threadgroups), and, after the body and a threadgroup
barrier, every invocation calls ``DispatchMesh`` with it once, as HLSL requires. An early ``return`` leaves a
one-iteration loop around the body instead of the function, so that every invocation still reaches the barrier and
the dispatch; a ``return`` inside a loop or ``switch`` cannot be rewritten that way and is refused, as are object
functions without a payload (HLSL's ``DispatchMesh`` always passes one) and other uses of the grid object.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .MetalAst import (
    AssignmentNode,
    CallNode,
    FunctionCallNode,
    InitializerListNode,
    MethodCallNode,
    PostfixOpNode,
    ReturnNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
)

__all__ = ["MetalMeshImport", "MetalMeshOutput", "MetalObjectFunction"]

_MESH_TYPE = re.compile(r"^(?:::)?(?:metal\s*::\s*)?mesh\s*<(?P<args>.*)>$", re.DOTALL)
_TOPOLOGY = {"point": 1, "line": 2, "triangle": 3}
_INDEX_TYPES = {1: "uint", 2: "uvec2", 3: "uvec3"}
_MESH_METHODS = frozenset(
    {"set_vertex", "set_primitive", "set_index", "set_indices", "set_primitive_count"}
)
_INDEX_VECTORS = {"uchar2": 2, "uchar4": 4}
_CHANGES = (AssignmentNode, CallNode, FunctionCallNode, MethodCallNode, PostfixOpNode)
_GRID_TYPE = re.compile(r"^(?:::)?(?:metal\s*::\s*)?mesh_grid_properties$")
_BREAKABLE = frozenset(
    {"ForNode", "WhileNode", "DoWhileNode", "RangeForNode", "SwitchNode"}
)


def _split_template_arguments(text):
    arguments = []
    depth = 0
    start = 0
    for index, character in enumerate(text):
        if character in "<([":
            depth += 1
        elif character in ">)]":
            depth -= 1
        elif character == "," and depth == 0:
            arguments.append(text[start:index].strip())
            start = index + 1
    arguments.append(text[start:].strip())
    return arguments


def _walk(node, seen=None):
    """Every AST node under ``node``, depth first; strings and numbers are leaves."""
    if seen is None:
        seen = set()
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk(item, seen)
        return
    if isinstance(node, dict):
        for item in node.values():
            yield from _walk(item, seen)
        return
    if id(node) in seen:
        return
    seen.add(id(node))
    yield node
    for value in getattr(node, "__dict__", {}).values():
        yield from _walk(value, seen)


def _returns_inside_breakable(node, inside=False, seen=None):
    """Whether a ``return`` under ``node`` sits inside a loop or ``switch``, where ``break`` would not leave it."""
    if seen is None:
        seen = set()
    if node is None or isinstance(node, (str, int, float, bool)):
        return False
    if isinstance(node, (list, tuple)):
        return any(_returns_inside_breakable(item, inside, seen) for item in node)
    if isinstance(node, dict):
        return any(
            _returns_inside_breakable(item, inside, seen) for item in node.values()
        )
    if id(node) in seen:
        return False
    seen.add(id(node))
    if isinstance(node, ReturnNode):
        return inside
    inside = inside or type(node).__name__ in _BREAKABLE
    return any(
        _returns_inside_breakable(value, inside, seen)
        for value in getattr(node, "__dict__", {}).values()
    )


def _value_type(declared):
    """The type ``declared`` without its reference and the address space of a local."""
    return re.sub(r"\b(?:thread|const)\b|&", " ", str(declared)).strip()


def _single_value(value):
    """The one value of the initializer ``value``: ``m`` for ``{m}`` and ``Mesh(m)``."""
    items = [value]
    if isinstance(value, InitializerListNode):
        items = value.elements
    elif isinstance(value, (VectorConstructorNode, FunctionCallNode)):
        items = value.args
    return items[0] if len(items) == 1 else None


def _drop_other_names(function, mesh_name, is_mesh_type):
    """Use ``mesh_name`` for the locals of ``function`` that name the same mesh: a copy is the same mesh in Metal."""
    declared = [item.name for item in function.params]
    declared += [
        node.name
        for node in _walk(getattr(function, "body", None))
        if isinstance(node, VariableNode) and node.vtype
    ]
    others = {mesh_name}

    def is_another_name(statement):
        if not isinstance(statement, AssignmentNode) or statement.operator != "=":
            return False
        name, value = statement.left, _single_value(statement.right)
        if (
            isinstance(name, VariableNode)
            and name.vtype
            and is_mesh_type(name.vtype)
            and isinstance(value, VariableNode)
            and value.name in others
            and declared.count(name.name) == declared.count(mesh_name) == 1
        ):
            others.add(name.name)
            return True
        return False

    def drop(statements):
        statements[:] = [item for item in statements if not is_another_name(item)]

    lists = [getattr(function, "body", None)]
    lists += [
        value
        for node in _walk(lists[0])
        for value in getattr(node, "__dict__", {}).values()
    ]
    for statements in lists:
        if isinstance(statements, list):
            drop(statements)
    for node in _walk(getattr(function, "body", None)):
        if isinstance(node, VariableNode) and node.name in others:
            node.name = mesh_name


def function_is_stage(function):
    return getattr(function, "qualifier", None) == "mesh"


@dataclass
class MetalObjectFunction:
    """The CrossGL task-stage form of one Metal ``[[object]]`` function."""

    function: object
    payload: object
    grid: object = None
    grid_size: str = ""
    invocation: str = ""
    added_invocation: bool = False
    wraps_returns: bool = False


@dataclass
class MetalMeshOutput:
    """The CrossGL form of one Metal mesh function's ``metal::mesh`` parameter."""

    function: object
    parameter: object
    vertex_type: str
    primitive_type: str | None
    max_vertices: int
    max_primitives: int
    topology: str
    payload_parameters: set = field(default_factory=set)
    vertices: str = ""
    primitives: str = ""
    indices: str = ""

    @property
    def index_width(self):
        return _TOPOLOGY[self.topology]

    @property
    def arrays(self):
        """The names of the output arrays, in the order in which functions take them."""
        return [name for name in (self.vertices, self.primitives, self.indices) if name]


class MetalMeshImport:
    """Mixin for :class:`MetalToCrossGLConverter`: Metal mesh functions as CrossGL mesh stages."""

    current_metal_mesh_output = None
    current_metal_object_function = None
    # The functions of a program with mesh functions, by name.
    metal_mesh_callees = None

    def collect_metal_mesh_callees(self, functions):
        self.metal_mesh_callees = None
        self.metal_mesh_arguments = {}
        if not any(map(function_is_stage, functions)):
            return
        self.metal_mesh_callees = {}
        for function in functions:
            self.metal_mesh_callees.setdefault(function.name, []).append(function)
        for function in functions:
            parameter = self.metal_mesh_parameter(function)
            if parameter is None:
                continue
            _drop_other_names(function, parameter.name, self.is_metal_mesh_type)
            for node in _walk(getattr(function, "body", None)):
                if isinstance(node, FunctionCallNode):
                    if node.name in self.metal_mesh_callees:
                        self.metal_mesh_arguments.update(
                            (id(argument), argument) for argument in node.args
                        )

    def metal_mesh_parameter(self, function):
        """The mesh object that ``function`` takes, or ``None``."""
        for parameter in function.params:
            kind = getattr(parameter, "vtype", "")
            if str(kind).strip() != "auto" and self.is_metal_mesh_type(kind):
                return parameter
        return None

    def is_metal_mesh_type(self, declared):
        """Whether a mesh object can be declared ``declared``, which may be a reference or ``auto``."""
        kind = _value_type(declared)
        return kind == "auto" or isinstance(self.metal_mesh_type_arguments(kind), tuple)

    def is_metal_mesh_object(self, node):
        output = self.current_metal_mesh_output
        return (
            output is not None
            and isinstance(node, VariableNode)
            and node.name == output.parameter.name
        )

    def metal_mesh_type_arguments(self, metal_type):
        """``(V, P, NV, NP, topology)`` for a ``metal::mesh`` type, or a string explaining why it is not one."""
        resolved = str(self.resolve_type_alias(str(metal_type)) or "").strip()
        match = _MESH_TYPE.match(resolved)
        if match is None:
            return None
        arguments = _split_template_arguments(match.group("args"))
        if len(arguments) != 5:
            return f"metal::mesh type {resolved} does not have five template arguments"
        vertex_type, primitive_type, max_vertices, max_primitives, topology = arguments
        extents = []
        for label, text in (("vertex", max_vertices), ("primitive", max_primitives)):
            value = self.evaluate_concrete_array_extent(text)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                return f"metal::mesh {label} count '{text}' is not a positive integer constant"
            extents.append(value)
        topology_name = re.sub(r"\s+", "", topology).rsplit("::", 1)[-1]
        if topology_name not in _TOPOLOGY:
            return f"metal::mesh topology '{topology}' is not point, line or triangle"
        primitive = (
            None
            if re.sub(r"\s+", "", primitive_type) in {"void", "metal::void"}
            else primitive_type
        )
        return vertex_type, primitive, extents[0], extents[1], topology_name

    def plan_metal_mesh_function(self, function):
        """The :class:`MetalMeshOutput` of a ``[[mesh]]`` function, or ``None`` after recording its refusal."""
        name = function.name
        outputs = []
        for parameter in function.params:
            arguments = self.metal_mesh_type_arguments(getattr(parameter, "vtype", ""))
            if isinstance(arguments, str):
                self.refuse_import(f"Metal mesh function '{name}': {arguments}")
                return None
            if arguments is not None:
                outputs.append((parameter, arguments))
        if len(outputs) != 1:
            self.refuse_import(
                f"Metal mesh function '{name}' must take exactly one metal::mesh parameter, found {len(outputs)}"
            )
            return None
        parameter, (vertex, primitive, max_vertices, max_primitives, topology) = (
            outputs[0]
        )
        output = MetalMeshOutput(
            function=function,
            parameter=parameter,
            vertex_type=vertex,
            primitive_type=primitive,
            max_vertices=max_vertices,
            max_primitives=max_primitives,
            topology=topology,
        )
        for candidate in function.params:
            if any(
                getattr(attribute, "name", None) == "payload"
                for attribute in getattr(candidate, "attributes", []) or []
            ):
                output.payload_parameters.add(id(candidate))
        if not self.sets_metal_primitive_count(function, parameter.name):
            self.refuse_import(
                f"Metal mesh function '{name}' never calls set_primitive_count, which CrossGL's "
                "SetMeshOutputCounts takes the number of primitives from"
            )
            return None
        return output

    def sets_metal_primitive_count(self, function, mesh_name, seen=()):
        """Whether ``function``, or one that it passes its mesh object to, calls ``set_primitive_count``."""
        if function in seen:
            return False
        for node in _walk(list(getattr(function, "body", None) or [])):
            if isinstance(node, MethodCallNode):
                if (
                    node.method == "set_primitive_count"
                    and isinstance(node.object, VariableNode)
                    and node.object.name == mesh_name
                ):
                    return True
            elif isinstance(node, FunctionCallNode):
                positions = [
                    index
                    for index, argument in enumerate(node.args)
                    if isinstance(argument, VariableNode) and argument.name == mesh_name
                ]
                if any(
                    self.sets_metal_primitive_count(
                        helper, helper.params[index].name, (*seen, function)
                    )
                    for helper in self.metal_mesh_callees.get(node.name, ())
                    for index in positions
                    if index < len(helper.params)
                ):
                    return True
        return False

    def reserve_metal_mesh_names(self, output):
        base = output.parameter.name
        output.vertices = self.reserve_generated_identifier(f"{base}_vertices")
        if output.primitive_type is not None:
            output.primitives = self.reserve_generated_identifier(f"{base}_primitives")
        output.indices = self.reserve_generated_identifier(f"{base}_indices")

    def metal_mesh_helper_output(self, function):
        """The mesh object that a function outside the stages takes, or ``None``."""
        if self.metal_mesh_callees is None or getattr(function, "qualifier", None):
            return None
        parameter = self.metal_mesh_parameter(function)
        if parameter is None:
            return None
        output = MetalMeshOutput(
            function,
            parameter,
            *self.metal_mesh_type_arguments(_value_type(parameter.vtype)),
        )
        self.reserve_metal_mesh_names(output)
        return output

    def generate_metal_mesh_stage(self, function, **options):
        """A ``mesh { ... }`` stage block for one ``[[mesh]]`` function, or ``""`` when it is refused."""
        output = self.plan_metal_mesh_function(function)
        if output is None:
            return ""
        self.reserve_metal_mesh_names(output)
        previous = self.current_metal_mesh_output
        self.current_metal_mesh_output = output
        try:
            text = self.generate_function(
                function, stage_entry=function.name != "main", **options
            )
        finally:
            self.current_metal_mesh_output = previous
        return (
            "    // Mesh Shader\n"
            "    mesh {\n"
            + self.kernel_workgroup_size_attribute(function)
            + text
            + "    }\n\n"
        )

    def metal_mesh_parameter_declaration(self, var):
        """The CrossGL declarations replacing a mesh function's ``metal::mesh`` or ``[[payload]]`` parameter."""
        output = self.current_metal_mesh_output
        if output is None or self.current_function is not output.function:
            return None
        if var is output.parameter:
            direction = "out" if function_is_stage(output.function) else "inout"
            declarations = [
                f"{direction} {self.map_type(output.vertex_type)} "
                f"{output.vertices}[{output.max_vertices}] @vertices"
            ]
            if output.primitive_type is not None:
                declarations.append(
                    f"{direction} {self.map_type(output.primitive_type)} "
                    f"{output.primitives}[{output.max_primitives}] @primitives"
                )
            declarations.append(
                f"{direction} {_INDEX_TYPES[output.index_width]} "
                f"{output.indices}[{output.max_primitives}] @indices"
            )
            return ", ".join(declarations)
        if id(var) in output.payload_parameters:
            raw_type = str(getattr(var, "vtype", "")).strip().rstrip("&").strip()
            return f"in {self.map_type(raw_type)} {self.render_identifier(var.name)} @mesh_payload"
        return None

    def metal_mesh_function_annotation(self, func):
        output = self.current_metal_mesh_output
        if output is None or output.function is not func or not function_is_stage(func):
            return ""
        return f"@outputtopology({output.topology})"

    def metal_mesh_argument(self, node):
        """The output arrays, which a function takes in place of the mesh object ``node``."""
        output = self.current_metal_mesh_output
        if id(node) not in self.metal_mesh_arguments:
            self.refuse_import(
                f"Metal mesh function '{output.function.name}' uses its metal::mesh parameter "
                f"'{node.name}' other than in statement-level set_* calls and as an argument"
            )
            return node.name
        return ", ".join(output.arrays)

    def generate_metal_mesh_statement(self, stmt, indent, is_main=False):
        """The CrossGL statements for one statement-level ``metal::mesh`` method call, or ``None``."""
        if not isinstance(stmt, MethodCallNode) or not self.is_metal_mesh_object(
            stmt.object
        ):
            return None
        output = self.current_metal_mesh_output
        method = stmt.method
        if method not in _MESH_METHODS:
            self.refuse_import(
                f"Metal mesh function '{output.function.name}' calls metal::mesh::{method}, which has no CrossGL form"
            )
            return None
        expected = 1 if method == "set_primitive_count" else 2
        if len(stmt.args) != expected:
            self.refuse_import(
                f"metal::mesh::{method} takes {expected} arguments, got {len(stmt.args)}"
            )
            return None
        pad = "    " * indent
        if method in ("set_index", "set_indices"):
            return f"\n{pad}".join(self.metal_mesh_index_stores(stmt, is_main)) + "\n"
        if method == "set_primitive_count":
            count = self.generate_expression(stmt.args[0], is_main)
            count = f"{count}u" if count.isdigit() else f"uint({count})"
            return f"SetMeshOutputCounts({output.max_vertices}u, {count});\n"
        array, kind = output.vertices, output.vertex_type
        if method == "set_primitive":
            array, kind = output.primitives, output.primitive_type
        if kind is None:
            self.refuse_import(
                "metal::mesh::set_primitive on a mesh whose primitive type is void"
            )
            return None
        index = self.generate_expression(stmt.args[0], is_main)
        value = stmt.args[1]
        if isinstance(value, InitializerListNode):
            value = self.generate_initializer_value(value, is_main, kind)
        else:
            value = self.generate_expression(value, is_main)
        return f"{array}[{index}] = {value};\n"

    def metal_mesh_index_stores(self, stmt, is_main):
        """The statements that store the vertex indices of ``set_index`` or ``set_indices``."""
        output = self.current_metal_mesh_output
        lines, count = [], 1
        first, value = stmt.args
        if stmt.method == "set_indices":
            kind = re.sub(
                r"\s+|metal::", "", str(self.expression_metal_type(value) or "")
            )
            count = _INDEX_VECTORS.get(kind.replace("packed_", ""), 0)
            if not count:
                self.refuse_import(
                    "metal::mesh::set_indices takes a uchar2 or a uchar4 of vertex indices"
                )
                return lines
        index = self.generate_expression(first, is_main)
        if any(isinstance(node, (*_CHANGES, UnaryOpNode)) for node in _walk(first)):
            # The index stands twice in the statement that stores it.
            name = self.reserve_generated_identifier(f"{output.parameter.name}_index")
            lines.append(f"uint {name} = uint({index});")
            index = name
        if count == 1:
            values = [self.generate_expression(value, is_main)]
        elif isinstance(value, VectorConstructorNode) and len(value.args) == count:
            values = [self.generate_expression(item, is_main) for item in value.args]
        else:
            name = self.reserve_generated_identifier(f"{output.parameter.name}_corners")
            lines.append(
                f"uvec{count} {name} = uvec{count}({self.generate_expression(value, is_main)});"
            )
            values = [f"{name}.{lane}" for lane in "xyzw"[:count]]
        width = output.index_width
        for offset, item in enumerate(values):
            if index.isdigit():
                primitive, corner = divmod(int(index) + offset, width)
                element = f"[{primitive}u][{corner}u]"
                if width == 1:
                    element = f"[{primitive}u]"
            else:
                place = f"({index})" if count == 1 else f"({index} + {offset}u)"
                element = f"[{place} / {width}u][{place} % {width}u]"
                if width == 1:
                    element = f"[{index} + {offset}u]" if count > 1 else f"[{index}]"
            # An index is a uchar, so the stored one is the value modulo 256.
            item = f"{int(item) & 255}u" if item.isdigit() else f"uint({item}) & 255u"
            lines.append(f"{output.indices}{element} = {item};")
        return lines

    def plan_metal_object_function(self, function):
        """The :class:`MetalObjectFunction` of an ``[[object]]`` function, or ``None`` after recording its refusal."""
        name = function.name
        payloads = [
            parameter
            for parameter in function.params
            if any(
                getattr(attribute, "name", None) == "payload"
                for attribute in getattr(parameter, "attributes", []) or []
            )
        ]
        grids = [
            parameter
            for parameter in function.params
            if _GRID_TYPE.match(
                re.sub(r"\s+", "", str(getattr(parameter, "vtype", "")))
            )
        ]
        if len(payloads) != 1:
            self.refuse_import(
                f"Metal object function '{name}' must take exactly one [[payload]] parameter for CrossGL's "
                f"DispatchMesh, found {len(payloads)}"
            )
            return None
        if len(grids) > 1:
            self.refuse_import(
                f"Metal object function '{name}' takes more than one mesh_grid_properties parameter"
            )
            return None
        payload = payloads[0]
        if "object_data" not in {
            str(qualifier) for qualifier in getattr(payload, "qualifiers", []) or []
        } or not str(getattr(payload, "vtype", "")).strip().endswith("&"):
            self.refuse_import(
                f"Metal object function '{name}': payload '{payload.name}' must be an object_data reference"
            )
            return None
        plan = MetalObjectFunction(
            function=function, payload=payloads[0], grid=grids[0] if grids else None
        )
        body = list(getattr(function, "body", None) or [])
        if plan.grid is not None:
            methods = {
                node.method
                for node in _walk(body)
                if isinstance(node, MethodCallNode)
                and isinstance(node.object, VariableNode)
                and node.object.name == plan.grid.name
            }
            unsupported = sorted(methods - {"set_threadgroups_per_grid"})
            if unsupported:
                self.refuse_import(
                    f"Metal object function '{name}' calls mesh_grid_properties::{', '.join(unsupported)}, "
                    "which has no CrossGL form"
                )
                return None
        if _returns_inside_breakable(body):
            self.refuse_import(
                f"Metal object function '{name}' returns from inside a loop or switch; every invocation must "
                "reach the DispatchMesh that ends a CrossGL task entry"
            )
            return None
        plan.wraps_returns = any(isinstance(node, ReturnNode) for node in _walk(body))
        return plan

    def reserve_metal_object_names(self, plan):
        if plan.grid is None:
            return
        plan.grid_size = self.reserve_generated_identifier(
            f"{plan.grid.name}_threadgroups"
        )
        for parameter in plan.function.params:
            if any(
                getattr(attribute, "name", None) == "thread_index_in_threadgroup"
                for attribute in getattr(parameter, "attributes", []) or []
            ):
                plan.invocation = self.render_identifier(parameter.name)
                return
        plan.invocation = self.reserve_generated_identifier("object_invocation")
        plan.added_invocation = True

    def generate_metal_object_stage(self, function, **options):
        """A ``task { ... }`` stage block for one ``[[object]]`` function, or ``""`` when it is refused."""
        plan = self.plan_metal_object_function(function)
        if plan is None:
            return ""
        self.reserve_metal_object_names(plan)
        previous = self.current_metal_object_function
        self.current_metal_object_function = plan
        try:
            text = self.generate_function(
                function, stage_entry=function.name != "main", **options
            )
        finally:
            self.current_metal_object_function = previous
        body_start = text.find("{\n")
        body = text[body_start:] if body_start >= 0 else text
        if plan.grid is not None and re.search(
            rf"\b{re.escape(plan.grid.name)}\b", body
        ):
            self.refuse_import(
                f"Metal object function '{function.name}' uses its mesh_grid_properties parameter "
                f"'{plan.grid.name}' other than in statement-level set_threadgroups_per_grid calls"
            )
            return ""
        return (
            "    // Task Shader\n"
            "    task {\n"
            + self.kernel_workgroup_size_attribute(function)
            + text
            + "    }\n\n"
        )

    def active_metal_object_function(self, func=None):
        plan = self.current_metal_object_function
        if plan is None:
            return None
        if func is not None and plan.function is not func:
            return None
        if func is None and self.current_function is not plan.function:
            return None
        return plan

    def metal_object_parameter_declaration(self, var):
        plan = self.active_metal_object_function()
        if plan is None:
            return None
        if var is plan.payload:
            return ""
        if var is plan.grid:
            if plan.added_invocation:
                return f"uint {plan.invocation} @gl_LocalInvocationIndex"
            return ""
        return None

    def metal_object_body_prologue(self, func, indent):
        plan = self.active_metal_object_function(func)
        if plan is None:
            return ""
        pad = "    " * indent
        raw_type = str(getattr(plan.payload, "vtype", "")).strip().rstrip("&").strip()
        code = (
            f"{pad}groupshared {self.map_type(raw_type)} "
            f"{self.render_identifier(plan.payload.name)};\n"
        )
        if plan.grid is not None:
            code += (
                f"{pad}groupshared uvec3 {plan.grid_size};\n"
                f"{pad}if ({plan.invocation} == 0u) {{\n"
                f"{pad}    {plan.grid_size} = uvec3(0u);\n"
                f"{pad}}}\n"
                f"{pad}workgroupBarrier();\n"
            )
        if plan.wraps_returns:
            once = self.reserve_generated_identifier("object_body")
            code += f"{pad}for (uint {once} = 0u; {once} < 1u; {once}++) {{\n"
        return code

    def metal_object_body_indent(self, func):
        plan = self.active_metal_object_function(func)
        return 1 if plan is not None and plan.wraps_returns else 0

    def metal_object_body_epilogue(self, func, indent):
        plan = self.active_metal_object_function(func)
        if plan is None:
            return ""
        pad = "    " * indent
        code = f"{pad}}}\n" if plan.wraps_returns else ""
        payload = self.render_identifier(plan.payload.name)
        if plan.grid is None:
            return (
                code
                + f"{pad}workgroupBarrier();\n{pad}DispatchMesh(0u, 0u, 0u, {payload});\n"
            )
        size = plan.grid_size
        return code + (
            f"{pad}workgroupBarrier();\n"
            f"{pad}DispatchMesh({size}.x, {size}.y, {size}.z, {payload});\n"
        )

    def generate_metal_object_statement(self, stmt, is_main=False):
        """``set_threadgroups_per_grid`` stores the grid size; ``None`` for other statements."""
        plan = self.active_metal_object_function()
        if (
            plan is None
            or plan.grid is None
            or not isinstance(stmt, MethodCallNode)
            or not isinstance(stmt.object, VariableNode)
            or stmt.object.name != plan.grid.name
        ):
            return None
        if stmt.method != "set_threadgroups_per_grid" or len(stmt.args) != 1:
            return None
        value = self.generate_expression(stmt.args[0], is_main)
        return f"{plan.grid_size} = uvec3({value});\n"

    def generate_metal_object_return(self, stmt):
        """``break`` out of the one-iteration loop for an object function's ``return``; ``None`` otherwise."""
        plan = self.active_metal_object_function()
        if plan is None or not plan.wraps_returns or not isinstance(stmt, ReturnNode):
            return None
        return "break;\n"
