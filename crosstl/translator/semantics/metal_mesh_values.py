"""Mesh outputs that a program writes member by member, stored as whole values for Metal.

HLSL, GLSL and SPIR-V let a mesh stage write each member, column or component of an output by itself, in any place::

    for (uint i = 0; i < 6; i++) { v[i].position = corner(i); }
    for (uint j = 0; j < 6; j++) { v[j].uv = uv(j); }

Metal's ``mesh.set_vertex(i, value)`` stores a whole vertex, and nothing reads one back. :func:`store_whole_mesh_values`
gives the entry points of Metal output a form in which each store is a whole value:

* Where one list of statements writes everything of an element that the function writes to it, a local collects the
  parts, and the last of them is followed by the store. That is the usual ``v[i].position = ...; v[i].uv = ...;``.
* Else the output is an array in threadgroup memory, which the invocations share as they share the outputs, and each
  of them copies some of its elements at the end. The two loops above are such a case, and so are invocations that write
  different members of one vertex.

Metal links scalars and vectors only. Where the parts of a matrix or an array are written, the output gets a structure
with a member for each of its columns and elements, as those of vertex functions do (:mod:`.nested_stage_interfaces`).
"""

from __future__ import annotations

from math import prod

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .composite_varyings import structures_used_whole
from .glsl_mesh_stages import workgroup_sizes
from .hub_types import iter_functions
from .mesh_element_writes import ElementWrites, is_element, slots_under
from .mesh_index_writes import written_place
from .mesh_output_order import (
    _call,
    _element,
    _for_each,
    _has_one_invocation,
    _name,
    _outputs,
    _store,
    _uint,
    _write_out_helpers,
)
from .nested_stage_interfaces import copies_of, stage_interfaces
from .rewrite import clone, set_child
from .single_exit import single_exit_body
from .stage_varyings import (
    FreshNames,
    literal_int,
    member_type,
    semantic,
    stage_name,
    stages,
    type_name,
)
from .written_stage_inputs import _entries

__all__ = ["MetalMeshValueError", "store_whole_mesh_values"]

_ROLES = {"vertices": "vertex", "primitives": "primitive"}
_INDEX = "gl_LocalInvocationIndex"
_INDICES = frozenset({_INDEX, "SV_GroupIndex"})
# The parameters that differ between the invocations of a workgroup.
_INVOCATION = _INDICES | {
    "gl_LocalInvocationID",
    "gl_GlobalInvocationID",
    "SV_GroupThreadID",
    "SV_DispatchThreadID",
}
_THREADGROUP_BYTES = 32768


class MetalMeshValueError(TranslationDiagnostic):
    """A mesh stage whose outputs Metal output cannot store as whole values."""

    code = f"{CODE_PREFIX}metal-mesh-value-unsupported"


def store_whole_mesh_values(program, target) -> None:
    """Store whole vertices and primitives in the mesh entry points of ``program``, for Metal output."""
    if target != "metal" or not isinstance(program, A.ShaderNode):
        return
    meshes = [stage for stage in stages(program) if stage_name(stage) == "mesh"]
    if not meshes:
        return
    entries = {id(function): structs for function, _all, structs in _entries(program)}
    for stage in meshes:
        function = stage.entry_point
        if isinstance(getattr(function, "body", None), A.BlockNode):
            _Mesh(program, stage, entries.get(id(function), {})).rewrite()


def _bytes(kind, structs):
    """The bytes that a value of ``kind`` takes in Metal's memory, rounded up."""
    if isinstance(kind, A.ArrayType):
        return (literal_int(kind.size) or 1) * _bytes(kind.element_type, structs)
    if isinstance(kind, A.MatrixType):
        return int(kind.cols) * (8 if int(kind.rows) == 2 else 16)
    if isinstance(kind, A.VectorType):
        return 8 if int(kind.size) == 2 else 16
    struct = structs.get(type_name(kind))
    if struct is None:
        return 4
    size = sum(_bytes(member_type(member), structs) for member in struct.members or [])
    return (size + 15) // 16 * 16


class _Mesh:
    def __init__(self, program, stage, structs):
        self.program, self.stage, self.structs = program, stage, structs
        self.function = stage.entry_point
        self.fresh = FreshNames(program)
        self.is_single = _has_one_invocation(stage)
        self.outputs = {
            role: parameter
            for role, parameter in _outputs(self.function).items()
            if role in _ROLES
            and type_name(parameter.param_type.element_type) in structs
        }

    def rewrite(self):
        if any(map(self.is_passed, self.outputs.values())):
            _write_out_helpers(
                self.program, self.stage, "metal", _outputs(self.function)
            )
        shared = []
        for role, parameter in self.outputs.items():
            writes = self.element_writes(parameter)
            if writes.writes_wholes():
                continue
            regions = writes.regions()
            if regions is None:
                shared.append((role, parameter))
            else:
                self.collect_in_locals(role, parameter, regions)
        if shared:
            self.collect_in_shared_memory(shared)
        self.split_composites()

    def is_passed(self, parameter):
        """Whether a function takes the whole output."""
        elements = {
            id(node.array_expr)
            for node in self.function.body.walk()
            if isinstance(node, A.ArrayAccessNode)
        }
        return any(
            isinstance(node, A.IdentifierNode)
            and node.name == parameter.name
            and id(node) not in elements
            for node in self.function.body.walk()
        )

    def element_writes(self, parameter):
        written = {}
        for function in iter_functions(self.program):
            changed, given = set(), set()
            for position, each in enumerate(function.parameters or []):
                qualifiers = {str(name).lower() for name in each.qualifiers or []}
                changed.update([position] if qualifiers & {"out", "inout"} else [])
                given.update([position] if "out" in qualifiers else [])
            # Overloads share a name.
            before = written.get(function.name, (changed, given))
            written[function.name] = changed | before[0], given & before[1]
        invocation = None
        if not self.is_single:
            invocation = _INVOCATION | {
                each.name
                for each in self.function.parameters or []
                if semantic(each) in _INVOCATION
            }
        struct = self.structs[type_name(parameter.param_type.element_type)]
        return ElementWrites(
            self.function,
            parameter.name,
            struct,
            self.structs,
            invocation,
            written,
        )

    # One local for each element --------------------------------------------------------------------------------------
    def collect_in_locals(self, role, parameter, regions):
        inserted = {}
        for region in regions:
            local = self.fresh(f"mesh_{_ROLES[role]}")
            region.use(parameter.name, local)
            kind = clone(parameter.param_type.element_type)
            store = _store(_element(parameter.name, clone(region.index)), _name(local))
            around = inserted.setdefault(id(region.statements), (region.statements, []))
            around[1].append((region.first, 0, A.VariableNode(local, kind)))
            around[1].append((region.last + 1, -1, store))
        for statements, added in inserted.values():
            for position, _order, statement in sorted(
                added, key=lambda item: item[:2], reverse=True
            ):
                statements.insert(position, statement)

    # An array that the invocations share -----------------------------------------------------------------------------
    def collect_in_shared_memory(self, outputs):
        size = sum(_bytes(each.param_type, self.structs) for _role, each in outputs)
        if size > _THREADGROUP_BYTES:
            raise MetalMeshValueError(
                f"the mesh function '{self.function.name}' writes its outputs in parts, in places that need {size} "
                f"bytes to collect them, and Metal has {_THREADGROUP_BYTES} bytes of threadgroup memory",
                target="metal",
            )
        body = self.function.body
        statements = single_exit_body(self.function, body.statements, self.fresh)
        if statements is None:
            raise MetalMeshValueError(
                f"the mesh function '{self.function.name}' writes its outputs in parts and returns from inside a "
                "loop or a switch, where not all of them are stored",
                target="metal",
            )
        if statements and isinstance(statements[-1], A.ReturnNode):
            statements.pop()
        body.statements = statements
        declared, copies = [], []
        for role, parameter in outputs:
            values = self.fresh(f"mesh_{role}")
            for parent, field, key, node in list(slots_under(body)):
                if isinstance(node, A.IdentifierNode) and node.name == parameter.name:
                    set_child(parent, field, key, _name(values))
            qualifiers = [] if self.is_single else ["groupshared"]
            kind = clone(parameter.param_type)
            declared.append(A.VariableNode(values, kind, qualifiers=qualifiers))
            index = self.fresh(f"{_ROLES[role]}_index")
            copy = _store(
                _element(parameter.name, _name(index)), _element(values, _name(index))
            )
            copies.append(_for_each(index, clone(parameter.param_type.size), [copy]))
        if not self.is_single:
            copies = [_call("workgroupBarrier"), *self.shared_out(copies)]
        body.statements = [*declared, *statements, *copies]

    def shared_out(self, loops):
        """``loops`` over all elements, so that the invocations share the work between them."""
        invocation = self.invocation_index()
        sizes = [
            literal_int(size) for size in workgroup_sizes(self.stage, "") or [None]
        ]
        if None in sizes:
            first = A.BinaryOpNode(_name(invocation), "==", _uint(0))
            return [A.IfNode(first, A.BlockNode(loops))]
        for loop in loops:
            index = loop.init.name
            loop.init.initial_value = _name(invocation)
            loop.update = A.AssignmentNode(_name(index), _uint(prod(sizes)), "+=")
        return loops

    def invocation_index(self):
        for parameter in self.function.parameters or []:
            if semantic(parameter) in _INDICES:
                return parameter.name
        name = self.fresh("invocation_index")
        self.function.parameters.append(
            A.ParameterNode(
                name, A.PrimitiveType("uint"), attributes=[A.AttributeNode(_INDEX)]
            )
        )
        return name

    # Matrices and arrays ---------------------------------------------------------------------------------------------
    def split_composites(self):
        """Store the columns and elements of an output's matrices and arrays, where the function writes parts."""
        structs = {
            type_name(parameter.param_type.element_type): parameter
            for parameter in self.outputs.values()
        }
        split = structures_used_whole(
            self.program, [self.structs[name] for name in structs]
        )
        for name in structs.keys() & split:
            parameter = structs[name]
            interfaces = stage_interfaces(self.program, "metal")
            flat, places = interfaces.flat_struct(self.structs[name], self.structs)
            parameter.param_type = A.ArrayType(
                A.NamedType(flat), parameter.param_type.size
            )
            for parent, field, key, node in list(slots_under(self.function.body)):
                target, value = written_place(node)
                if not is_element(target, parameter.name) or isinstance(
                    parent, A.ExpressionStatementNode
                ):
                    continue
                stored, before = self.fresh("mesh_stored"), []
                if not isinstance(value, A.IdentifierNode):
                    local = self.fresh("mesh_value")
                    before.append(A.VariableNode(local, A.NamedType(name), value))
                    value = _name(local)
                before.append(A.VariableNode(stored, A.NamedType(flat)))
                before += copies_of(value.name, stored, places)
                block = A.BlockNode([*before, _store(target, _name(stored))])
                set_child(parent, field, key, block)
            interfaces.release_members()
