"""Pointers in the structures that the host fills, for targets where only a binding names a buffer.

A CUDA or HIP host puts device addresses in a kernel argument or a ``__constant__`` structure::

    struct Csr { const int* row; const float* val; int rows; };
    __global__ void spmv(Csr A, const float* x, float* y) { ... A.val[A.row[r]] * x[r] ... }

No other target has a type for such an address. :func:`bind_host_pointers` gives each pointer a buffer of its own, bound
after the resources the program has, and the structure keeps the places of the pointers, so the host copies the same
bytes (:mod:`.unread_pointer_members`)::

    fn spmv(Csr A, A_row: array<i32>, A_val: array<f32>, x: array<f32>, ...) { ... A_val[A_row[r]] * x[r] ... }

A function that uses the structure as a whole builds a local one from the buffers, which :mod:`.pointer_members` takes
apart again. A buffer is read-only when the program only reads elements through the members of that name. A structure
with an array of pointers, or with pointers to memory that holds pointers, is left as it is.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import is_generic_pointer_type
from ..codegen.hlsl_entry_arguments import (
    ENTRY_ARGUMENT_ANNOTATION,
    entry_argument_owners,
)
from .array_element_buffers import _SCALARS
from .declaration_scopes import declared_names, read_names
from .hub_types import call_name, element_type_node, iter_functions, iter_structs
from .memory_places import literal_int
from .pointer_members import _type_names
from .rewrite import child_slots, clone, get_child, set_child
from .warp import _entries

__all__ = ["bind_host_pointers"]

# Their output keeps the pointers.
_KEEPS = frozenset({"", "cgl", "crossgl", "cuda", "hip", "mojo"})
_LONG_TARGETS = frozenset({"directx", "hlsl", "rust"})
_BLOCK_PER_ARGUMENT = frozenset({"opengl", "glsl", "webgl", "gles", "essl"})
_WRITES = frozenset({"++", "--", "&", "&mut"})


class _Unbound(Exception):
    """The structure holds an address in a way that no binding stands for."""


def _parents(root):
    """``(node, holder, field, key)`` for each node under ``root``."""
    pending = [root]
    while pending:
        holder = pending.pop()
        for field, key in child_slots(holder):
            node = get_child(holder, field, key)
            yield node, holder, field, key
            pending.append(node)


def _whole_structures(type_node, structs):
    """The structures that memory of ``type_node`` holds, with the ones inside them."""
    while type_node is not None and not is_generic_pointer_type(type_node):
        struct = structs.get(getattr(type_node, "name", None))
        if struct is not None:
            yield struct
            for member in struct.members or []:
                yield from _whole_structures(member.member_type, structs)
        type_node = element_type_node(type_node)


def _plain(type_node):
    """A copy of ``type_node`` with the scalar names that the generators know in a buffer."""
    name = getattr(type_node, "name", None)
    if isinstance(type_node, A.PrimitiveType) and name in _SCALARS:
        return A.PrimitiveType(_SCALARS[name])
    return clone(type_node)


def _binding(declaration):
    for attribute in getattr(declaration, "attributes", None) or []:
        if attribute.name == "binding" and attribute.arguments:
            return literal_int(attribute.arguments[0])
    return None


def _is_value(declaration):
    """Whether an unbound declaration is a block or a kernel's plain argument, rather than an input or a resource."""
    if isinstance(declaration, A.VariableNode):
        return "uniform" in (declaration.qualifiers or [])
    kind = getattr(declaration, "param_type", None)
    return not declaration.attributes and not isinstance(kind, A.ArrayType)


class _Binder:
    def __init__(self, program, target, unread):
        self.unread = unread
        self.program, self.target = program, target
        self.structs = {
            s.name: s for s in iter_structs(program) if isinstance(s, A.StructNode)
        }
        self.functions = list(iter_functions(program))
        self.taken = read_names(program) | declared_names(program) | set(self.structs)
        self.taken |= {str(function.name) for function in self.functions}
        self.written = None
        self.placed = {}
        self.layouts = (
            {}
        )  # id(the type behind a pointer) -> the ``@buffer_layout`` of the pointer

    def fresh(self, name):
        while name in self.taken:
            name += "_"
        self.taken.add(name)
        return name

    # -- The pointers of a structure ------------------------------------------------------------------------------------

    def pointers(self, type_node, path=()):
        """Path -> pointee type. An unread pointer reserves a binding number but needs no buffer."""
        struct = self.structs.get(getattr(type_node, "name", None))
        if struct is None or struct.generic_params:
            return {}
        found = {}
        for member in struct.members or []:
            kind, place = member.member_type, (*path, member.name)
            if (struct.name, member.name) in self.unread:
                found[place] = None
            elif is_generic_pointer_type(kind):
                (pointee,) = kind.generic_args
                if getattr(pointee, "name", None) == "void":
                    raise _Unbound
                for inner in _whole_structures(pointee, self.structs):
                    if any(
                        is_generic_pointer_type(m.member_type) for m in inner.members
                    ):
                        raise _Unbound
                if is_generic_pointer_type(pointee):
                    raise _Unbound
                found[place] = pointee
                self.layouts[id(pointee)] = [
                    attribute
                    for attribute in member.attributes or []
                    if attribute.name == "buffer_layout"
                ]
            elif isinstance(kind, A.ArrayType):
                if any(
                    is_generic_pointer_type(m.member_type)
                    for inner in _whole_structures(kind, self.structs)
                    for m in inner.members
                ) or is_generic_pointer_type(element_type_node(kind)):
                    raise _Unbound
            else:
                found.update(self.pointers(kind, place))
        return found

    def writable(self, member):
        """Whether the program may write through a pointer member called ``member``."""
        if self.written is None:
            self.written = set()
            for function in self.functions:
                self._find_writes(function.body)
        return member in self.written

    def _find_writes(self, body):
        if not isinstance(body, A.ASTNode):
            return
        holders = {
            id(node): (holder, field) for node, holder, field, _k in _parents(body)
        }
        for node, *_place in _parents(body):
            if not isinstance(node, (A.MemberAccessNode, A.PointerAccessNode)):
                continue
            holder, field = holders[id(node)]
            element = isinstance(holder, A.ArrayAccessNode) and field in (
                "array",
                "array_expr",
            )
            place = node
            while isinstance(
                holder, (A.ArrayAccessNode, A.MemberAccessNode, A.SwizzleNode)
            ) and field not in ("index", "index_expr"):
                place = holder
                holder, field = holders.get(id(place), (None, None))
            if (
                not element
                or isinstance(holder, A.FunctionCallNode)
                or (
                    isinstance(holder, A.AssignmentNode) and field in ("left", "target")
                )
                or (
                    isinstance(holder, A.UnaryOpNode)
                    and str(holder.operator).replace("post", "") in _WRITES
                )
            ):
                self.written.add(node.member)

    # -- Bindings -------------------------------------------------------------------------------------------------------

    def next_binding(self, entry, owners):
        """The first number after the ones that the program and ``entry``, or every kernel, use or will be given."""
        module = [
            *(self.program.global_variables or []),
            *(self.program.cbuffers or []),
        ]
        entries = [entry] if entry is not None else list(_entries(self.program))
        if owners:
            entries = [function for function in entries if function.name in owners]
        numbers = [0]
        for function in entries or [None]:
            used, unbound = set(), 0
            name = getattr(function, "name", None)
            for declaration in [
                *(d for d in module if name in (entry_argument_owners(d) or (name,))),
                *(getattr(function, "parameters", None) or []),
            ]:
                number = _binding(declaration)
                if number is not None:
                    used.add(number)
                elif _is_value(declaration):
                    unbound += 1
            # The plain arguments of a kernel share one block, except in GLSL.
            if self.target not in _BLOCK_PER_ARGUMENT:
                unbound = min(unbound, 1)
            for number in range(len(used) + unbound):
                if unbound and number not in used:
                    used.add(number)
                    unbound -= 1
            numbers.append(max(used, default=-1) + 1)
        return max(numbers)

    def buffers(self, name, pointers, binding):
        """Path -> ``(name, type, attributes, access)`` of the buffer that stands for each pointer of ``name``."""
        integer = A.PrimitiveType("int")
        found = {}
        for number, (path, pointee) in enumerate(pointers.items(), binding):
            if pointee is None:
                continue
            found[path] = (
                self.fresh("_".join((name, *path))),
                A.ArrayType(_plain(pointee), None),
                [
                    A.AttributeNode("group", [A.LiteralNode(0, integer)]),
                    A.AttributeNode("binding", [A.LiteralNode(number, integer)]),
                    *(clone(a) for a in self.layouts[id(pointee)]),
                ],
                "read_write" if self.writable(path[-1]) else "read",
            )
        return found

    # -- Uses -----------------------------------------------------------------------------------------------------------

    def rewrite(self, function, name, type_node, buffers):
        """Read the pointers of the structure ``name`` from ``buffers`` in ``function``."""
        body = function.body
        if not isinstance(body, A.BlockNode):
            return
        uses, whole = [], False
        for node, holder, field, key in list(_parents(body)):
            if isinstance(node, A.VariableNode) and node.name == name:
                raise _Unbound
            path = self._path(node, name)
            if path in buffers:
                uses.append((holder, field, key, path))
                whole |= isinstance(holder, A.AssignmentNode) and field in (
                    "left",
                    "target",
                )
        selected = {id(get_child(h, f, k)) for h, f, k, _path in uses}
        whole |= self._used_whole(body, name, selected)
        if whole:
            local = self.fresh(f"{name}_value")
            for node, *_place in _parents(body):
                if isinstance(node, A.IdentifierNode) and node.name == name:
                    node.name = local
            value = self._value(A.IdentifierNode(name), type_node, (), buffers)
            body.statements.insert(
                0, A.VariableNode(local, clone(type_node), initial_value=value)
            )
            return
        for holder, field, key, path in uses:
            set_child(holder, field, key, A.IdentifierNode(buffers[path][0]))

    def _path(self, node, name):
        path = []
        while isinstance(node, A.MemberAccessNode):
            path.insert(0, node.member)
            node = node.object_expr
        if isinstance(node, A.IdentifierNode) and node.name == name:
            return tuple(path)
        return None

    def _used_whole(self, body, name, selected):
        """Whether a use of ``name`` is more than a read of one of its plain members."""
        pending = [(body, None)]
        while pending:
            node, holder = pending.pop()
            if id(node) in selected:
                continue
            path = self._path(node, name)
            if path is not None and not isinstance(holder, A.MemberAccessNode):
                kind = self._member_type(name, path)
                if not path or kind is None or self._has_pointers(kind):
                    return True
                if isinstance(holder, A.AssignmentNode) and node in (
                    holder.left,
                    getattr(holder, "target", None),
                ):
                    return True
            pending += [
                (get_child(node, field, key), node) for field, key in child_slots(node)
            ]
        return False

    def _member_type(self, name, path):
        kind = self.kinds[name]
        for member in path:
            struct = self.structs.get(getattr(kind, "name", None))
            kind = next(
                (
                    (m.member_type for m in struct.members if m.name == member)
                    if struct
                    else iter(())
                ),
                None,
            )
            if kind is None:
                # A component of a vector.
                return A.PrimitiveType("int") if struct is None else None
        return kind

    def _has_pointers(self, kind):
        return any(
            is_generic_pointer_type(member.member_type)
            for struct in _whole_structures(kind, self.structs)
            for member in struct.members or []
        )

    def _value(self, place, type_node, path, buffers):
        """The value of the structure at ``place``, with its pointers from ``buffers``."""
        values = []
        for member in self.structs[type_node.name].members or []:
            inner = (*path, member.name)
            access = A.MemberAccessNode(clone(place), member.name)
            if inner in buffers:
                values.append(A.IdentifierNode(buffers[inner][0]))
            elif self._has_pointers(member.member_type):
                values.append(self._value(access, member.member_type, inner, buffers))
            else:
                values.append(access)
        return A.ArrayLiteralNode(values)

    # -- Declarations ---------------------------------------------------------------------------------------------------

    def run(self):
        self.kinds = {}
        hosts = []
        for variable in list(self.program.global_variables or []):
            if (
                isinstance(variable, A.VariableNode)
                and "uniform" in (variable.qualifiers or [])
                and variable.initial_value is None
            ):
                hosts.append((variable, "var_type", None, ()))
        for block in self.program.cbuffers or []:
            # The names of a kernel's own arguments are other variables in another kernel.
            owners = entry_argument_owners(block)
            hosts += [(m, "member_type", None, owners) for m in block.members or []]
        for entry in _entries(self.program):
            for parameter in entry.parameters or []:
                if not {"inout", "out"} & set(parameter.qualifiers or []):
                    hosts.append((parameter, "param_type", entry, ()))
        filled = []
        for declaration, field, entry, owners in hosts:
            kind = getattr(declaration, field)
            try:
                pointers = self.pointers(kind)
                if not any(t is not None for t in pointers.values()):
                    continue
                self._bind(declaration, kind, entry, owners, pointers)
            except _Unbound:
                continue
            filled.append((declaration, field))
        for declaration, field in filled:
            self._keep_places(declaration, field)
        if filled:
            self._drop_unused()

    def _bind(self, declaration, kind, entry, owners, pointers):
        name = declaration.name
        self.kinds[name] = kind
        functions = self.functions if entry is None else [entry]
        if owners:
            functions = [function for function in functions if function.name in owners]
        users = [
            function
            for function in functions
            if name in read_names(function)
            and (
                entry is not None
                or all(p.name != name for p in function.parameters or [])
            )
        ]
        if not users:
            raise _Unbound
        for function in users:
            if any(
                isinstance(node, A.VariableNode) and node.name == name
                for node, *_place in _parents(function)
            ):
                raise _Unbound
        buffers = self.buffers(name, pointers, self.next_binding(entry, owners))
        for function in users:
            self.rewrite(function, name, kind, buffers)
        read = set().union(*(read_names(function) for function in users))
        for buffer, type_node, attributes, access in buffers.values():
            if buffer not in read:
                continue
            if entry is None:
                spelling = "StructuredBuffer" if access == "read" else "RWStructuredBuffer"  # fmt: skip
                variable = A.VariableNode(
                    buffer,
                    A.NamedType(spelling, [type_node.element_type]),
                    attributes=attributes,
                )
                if len(owners) == 1:
                    variable.add_annotation(ENTRY_ARGUMENT_ANNOTATION, owners[0])
                self.program.global_variables.append(variable)
                continue
            words = ["storage", access]
            parameter = A.ParameterNode(
                buffer, type_node, attributes=attributes, resource_qualifiers=words
            )
            entry.parameters = [*entry.parameters, parameter]
            if hasattr(entry, "params"):
                entry.params = entry.parameters

    def _keep_places(self, declaration, field):
        """Give ``declaration`` a structure whose pointers are integers of their size."""
        kind = getattr(declaration, field)
        setattr(declaration, field, A.NamedType(self._places(kind.name)))
        if field == "var_type" and hasattr(declaration, "vtype"):
            declaration.vtype = declaration.var_type

    def _drop_unused(self):
        """Drop the structures with pointers that nothing names any more."""
        while True:
            named = set()
            for node, *_place in _parents(self.program):
                if isinstance(node, A.FunctionCallNode):
                    named.add(call_name(node))
                for value in vars(node).values():
                    if isinstance(value, A.TypeNode):
                        named |= _type_names(value)
            kept = [
                struct
                for struct in self.program.structs
                if getattr(struct, "name", None) in named
                or getattr(struct, "name", None) not in self.placed
            ]
            if len(kept) == len(self.program.structs):
                return
            self.program.structs[:] = kept

    def _places(self, name):
        if name in self.placed:
            return self.placed[name]
        struct = clone(self.structs[name])
        self.placed[name] = struct.name = self.fresh(f"{name}_host")
        for member in struct.members or []:
            if is_generic_pointer_type(member.member_type):
                member.member_type = (
                    A.PrimitiveType("u64")
                    if self.target in _LONG_TARGETS
                    else A.VectorType(A.PrimitiveType("uint"), 2)
                )
            elif self._has_pointers(member.member_type):
                member.member_type = A.NamedType(self._places(member.member_type.name))
        self.program.structs.append(struct)
        self.structs[struct.name] = struct
        return struct.name


def bind_host_pointers(program, target, unread=()) -> None:
    """Bind a buffer for each pointer of the structures that the host gives the kernels of ``program``."""
    target = str(target or "").lower()
    if target in _KEEPS or not isinstance(program, A.ShaderNode):
        return
    if any(
        is_generic_pointer_type(getattr(member, "member_type", None))
        for struct in iter_structs(program)
        for member in getattr(struct, "members", None) or []
    ):
        _Binder(program, target, unread).run()
