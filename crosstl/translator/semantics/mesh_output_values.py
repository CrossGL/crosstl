"""Mesh outputs that a program writes in parts that a target does not have.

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

The other targets take the stores of members, and have limits of their own:

* An output that holds another structure gets a flat structure in GLSL and SPIR-V, where the members of the inner one
  have no locations of their own, and in HLSL, where DXC crashes when it writes SPIR-V for one. WGSL's outputs hold
  scalars and vectors only, as Metal's do, and slangc writes invalid SPIR-V for a matrix. The stores name the flat
  members (:mod:`.mesh_output_parts`), and only a member that is chosen by a computed index is collected first.
* Vulkan and Direct3D let no mesh stage read its outputs, so one that a program reads is collected.
* DXC crashes on a store to an element or a row of a matrix, so a matrix that a program writes that way is collected
  too, and stored whole.
"""

from __future__ import annotations

from math import prod

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .composite_varyings import structures_used_whole
from .glsl_mesh_stages import workgroup_sizes
from .hub_types import iter_functions, iter_structs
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
from .mesh_output_parts import (
    name_flat_members,
    read_shared_columns,
    shared_matrix_storage,
)
from .nested_stage_interfaces import copies_of, insert_struct_after, stage_interfaces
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

__all__ = ["MeshValueError", "mesh_parts_linked_apart", "store_whole_mesh_values"]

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
# The threadgroup memory of a mesh function, where the target sets a limit.
_THREADGROUP_BYTES = {"metal": ("Metal", 32768), "directx": ("Direct3D 12", 28672)}
_TARGETS = {
    name: name
    for name in ("directx", "metal", "opengl", "rust", "slang", "vulkan", "wgsl")
}
_TARGETS.update(glsl="opengl", hlsl="directx", spirv="vulkan", webgpu="wgsl")
_TARGETS["spir-v"] = "vulkan"
# What a member of an output cannot be, as :func:`_shapes` calls it. The output then has a member for each part of it.
_COMPOSITES = frozenset({"array", "matrix"})
_SPLIT_SHAPES = {
    # slangc writes invalid SPIR-V for a matrix, and takes an array of a primitive's for one of the vertices'.
    "slang": {"vertices": frozenset({"matrix"}), "primitives": _COMPOSITES},
    "wgsl": {"vertices": _COMPOSITES, "primitives": _COMPOSITES},
}
# Targets that take a nested structure in an output.
_NESTING_TARGETS = frozenset({"slang"})
# Targets whose outputs are memory of the workgroup.
_READING_TARGETS = frozenset({"wgsl"})


class MeshValueError(TranslationDiagnostic):
    """A mesh stage whose outputs cannot be collected and stored as whole values."""

    code = f"{CODE_PREFIX}mesh-value-unsupported"


def store_whole_mesh_values(program, target) -> None:
    """Store the vertices and primitives in the mesh entry points of ``program`` in the parts that ``target`` has."""
    target = _TARGETS.get(target)
    if target is None or not isinstance(program, A.ShaderNode):
        return
    meshes = [stage for stage in stages(program) if stage_name(stage) == "mesh"]
    if not meshes:
        return
    entries = {id(function): structs for function, _all, structs in _entries(program)}
    for stage in meshes:
        function = stage.entry_point
        if isinstance(getattr(function, "body", None), A.BlockNode):
            _Mesh(program, target, stage, entries.get(id(function), {})).rewrite()


def _shapes(struct, structs):
    """Which of ``"structure"``, ``"matrix"`` and ``"array"`` the members of ``struct`` are, at any depth."""
    found = set()
    for member in struct.members or []:
        kind = member_type(member)
        while isinstance(kind, A.ArrayType):
            found.add("array")
            kind = kind.element_type
        inner = structs.get(type_name(kind))
        if isinstance(kind, A.MatrixType):
            found.add("matrix")
        elif inner is not None:
            found |= {"structure", *_shapes(inner, structs)}
    return found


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


def mesh_parts_linked_apart(program, target) -> frozenset:
    """The structures whose matrices and arrays the fragment stage reads in parts, as a mesh stage writes them so."""
    target = _TARGETS.get(target)
    if target not in _SPLIT_SHAPES or not isinstance(program, A.ShaderNode):
        return frozenset()
    structs = {struct.name: struct for struct in iter_structs(program)}
    for stage in stages(program):
        if stage_name(stage) == "mesh" and any(
            _element_name(parameter) in _split_structures(structs, target, role)
            for role, parameter in _outputs(stage.entry_point).items()
        ):
            # An array takes the locations that its elements would take.
            return _split_structures(structs, target, "vertices")
    return frozenset()


def _split_structures(structs, target, role):
    """The names of those of ``structs`` with a member that the output ``role`` of ``target`` takes in parts only."""
    split = _SPLIT_SHAPES.get(target, {}).get(role)
    return frozenset(
        name
        for name, struct in structs.items()
        if split and split & _shapes(struct, structs)
    )


def _element_name(parameter):
    return type_name(parameter.param_type.element_type)


class _Mesh:
    def __init__(self, program, target, stage, structs):
        self.program, self.target = program, target
        self.stage, self.structs = stage, structs
        self.function = stage.entry_point
        self.fresh = FreshNames(program)
        self.is_single = _has_one_invocation(stage)
        self.shared_matrices = {}
        self.outputs = {
            role: parameter
            for role, parameter in _outputs(self.function).items()
            if role in _ROLES and _element_name(parameter) in structs
        }

    def rewrite(self):
        whole = {
            role: parameter
            for role, parameter in self.outputs.items()
            if self.target == "metal" or self.needs_whole_values(parameter)
        }
        flat = {} if self.target == "metal" else self.flat_structures()
        if any(self.is_passed(self.outputs[role]) for role in {*whole, *flat}):
            _write_out_helpers(
                self.program, self.stage, self.target, _outputs(self.function)
            )
        self.collect(whole)
        for role, (interfaces, structure) in flat.items():
            if not self.name_flat_members(role, structure):
                self.collect({role: self.outputs[role]})
                self.name_flat_members(role, structure)
            interfaces.release_members()
        if self.target == "metal":
            self.split_composites()

    def collect(self, outputs):
        """Store whole elements of ``outputs`` only."""
        shared = []
        for role, parameter in outputs.items():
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

    # Parts of a structure --------------------------------------------------------------------------------------------
    def flat_structures(self):
        """``{role: (interfaces, (flat structure, its members))}`` of the outputs that the target does not take."""
        found = {}
        for role, parameter in self.outputs.items():
            split = _split_structures(self.structs, self.target, role)
            struct = self.structs[_element_name(parameter)]
            if struct.name not in split and (
                self.target in _NESTING_TARGETS
                or "structure" not in _shapes(struct, self.structs)
            ):
                continue
            interfaces = stage_interfaces(self.program, self.target)
            interfaces.split = split
            structure = interfaces.flat_struct(struct, self.structs)
            found[role] = interfaces, structure
        return found

    def name_flat_members(self, role, structure):
        return name_flat_members(
            self.function, self.outputs[role], self.structs, *structure, self.fresh
        )

    def needs_whole_values(self, parameter):
        """Whether the function reads the output ``parameter``, or DXC would crash on a store in it."""
        if self.target in _READING_TARGETS:
            return False
        uses = self.element_writes(parameter).uses()
        kind = parameter.param_type.element_type
        return uses is None or any(
            how != "write"
            or self.target == "directx"
            and self.is_matrix_part(place, element, kind)
            for place, element, how in uses
        )

    def is_matrix_part(self, place, element, kind):
        """Whether ``place`` is an element, a row or a column of a matrix in ``element``, a value of ``kind``."""
        steps = []
        while place is not element:
            steps.append(place)
            if isinstance(place, A.ArrayAccessNode):
                place = place.array_expr
            elif isinstance(place, A.MemberAccessNode):
                place = place.object_expr
            else:
                place = place.vector_expr
        for step in reversed(steps):
            if isinstance(kind, A.MatrixType):
                return True
            if isinstance(kind, A.ArrayType):
                kind = kind.element_type
                continue
            struct = self.structs.get(type_name(kind))
            if struct is None:
                return False  # A component of a vector.
            kind = next(
                member_type(member)
                for member in struct.members
                if member.name == step.member
            )
        return False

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
        struct = self.structs[_element_name(parameter)]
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
        name, limit = _THREADGROUP_BYTES.get(self.target, (None, size))
        if size > limit:
            raise MeshValueError(
                f"the mesh function '{self.function.name}' writes its outputs in parts, in places that need {size} "
                f"bytes to collect them, and {name} has {limit} bytes of threadgroup memory",
                target=self.target,
            )
        body = self.function.body
        statements = single_exit_body(self.function, body.statements, self.fresh)
        if statements is None:
            raise MeshValueError(
                f"the mesh function '{self.function.name}' writes its outputs in parts and returns from inside a "
                "loop or a switch, where not all of them are stored",
                target=self.target,
            )
        if statements and isinstance(statements[-1], A.ReturnNode):
            statements.pop()
        body.statements = statements
        declared, copies = [], []
        for role, parameter in outputs:
            values = self.fresh(f"mesh_{role}")
            slots = list(slots_under(body))
            qualifiers = [] if self.is_single else ["groupshared"]
            kind = clone(parameter.param_type)
            index = self.fresh(f"{_ROLES[role]}_index")
            element = _element(values, _name(index))
            if self.target == "metal" and not self.is_single:
                struct = self.structs[_element_name(parameter)]
                storage = shared_matrix_storage(
                    slots, parameter.name, struct, self.fresh
                )
                if storage:
                    stored, matrices = storage
                    insert_struct_after(self.program, struct, stored)
                    kind.element_type = A.NamedType(stored.name)
                    self.shared_matrices[id(element)] = stored.name, matrices
            for parent, field, key, node in slots:
                if isinstance(node, A.IdentifierNode) and node.name == parameter.name:
                    set_child(parent, field, key, _name(values))
            declared.append(A.VariableNode(values, kind, qualifiers=qualifiers))
            copy = _store(_element(parameter.name, _name(index)), element)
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
            _element_name(parameter): parameter for parameter in self.outputs.values()
        }
        split = structures_used_whole(
            self.program, [self.structs[name] for name in structs]
        )
        for name, parameter in structs.items():
            interfaces = stage_interfaces(self.program, "metal")
            if name not in split and not interfaces.nested(
                parameter.param_type.element_type, self.structs
            ):
                continue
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
                storage, matrices = self.shared_matrices.get(id(value), (name, None))
                if not isinstance(value, A.IdentifierNode):
                    local = self.fresh("mesh_value")
                    before.append(A.VariableNode(local, A.NamedType(storage), value))
                    value = _name(local)
                before.append(A.VariableNode(stored, A.NamedType(flat)))
                copies = copies_of(value.name, stored, places)
                if matrices:
                    read_shared_columns(copies, matrices)
                before += copies
                block = A.BlockNode([*before, _store(target, _name(stored))])
                set_child(parent, field, key, block)
            interfaces.release_members()
