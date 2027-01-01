"""Memory places: what a CrossGL lvalue or pointer expression designates, as a root variable and a path from it.

``parts[i].hits[2]`` is the root ``parts`` and the path ``[i] .hits [2]``. A pointer to it is the same place, so
pointer arithmetic changes the last index of the path (``&data[i] + 1`` is ``data [i + 1]``), and a pointer variable
that only ever points into one root along one path shape is the integers in the path's brackets.
:mod:`.memory_pointers` uses this to write programs with pointers for targets that have none.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import NamedTuple

from .. import ast as A
from ..codegen.generic_pointer_deduction import STRUCTURED_BUFFER_TYPE_NAMES
from ..codegen.generic_pointer_spaces import function_body_nodes, is_null_pointer
from .hub_types import call_name, iter_structs, type_from_node

__all__ = [
    "INDEX",
    "MEMBER",
    "SWIZZLE",
    "VIEW",
    "Buffer",
    "Choice",
    "Element",
    "FunctionMemory",
    "_NeedsGlobal",
    "Place",
    "Scaled",
    "Slot",
    "Step",
    "TypeTable",
    "View",
    "array_elements",
    "is_null_pointer",
    "is_zero_literal",
    "literal_int",
    "memory_parameter_kind",
    "pointee_type",
    "pointer_array",
    "root_name",
    "storage_buffer",
    "changes_atomically",
    "writes_to",
]

INDEX, MEMBER, SWIZZLE, VIEW = "[", ".", "~", "@"
NULL = "null"  # The space of a pointer that is always null.
_WORKGROUP = frozenset({"workgroup", "threadgroup", "shared", "groupshared"})
_REFERENCE_SPACES = frozenset({"device", "threadgroup", "constant"})
_INCREMENTS = frozenset({"++", "--"})


class Slot(NamedTuple):
    """One bracket of the path of the pointer variable ``variable`` of the function instance ``owner``."""

    owner: int
    variable: str
    position: int


class Element(NamedTuple):
    """The bracket ``slot`` of the element ``index`` of an array of pointers."""

    slot: Slot
    index: A.ASTNode


class Step(NamedTuple):
    """The value of ``p++``, ``++p``, ``p--`` or ``--p`` on the pointer whose last bracket is ``slot``."""

    slot: Slot
    node: A.UnaryOpNode


class Choice(NamedTuple):
    """The index of ``condition ? p : q``."""

    condition: A.ASTNode
    when_true: tuple
    when_false: tuple


class _NeedsGlobal(Exception):
    """A helper has to name ``name``, which the entry point ``info`` declares."""

    def __init__(self, info, name):
        super().__init__(name)
        self.info, self.name = info, name


class _OneOfSeveral(Exception):
    """The pointer variable ``name`` of ``function`` points into any of the memories ``members``."""

    def __init__(self, function, name, members):
        super().__init__(name)
        self.key, self.members = (id(function), name), members


class Scaled(NamedTuple):
    """``factor`` times the sum of ``terms``: the bytes that many elements take."""

    terms: tuple
    factor: int


class View(NamedTuple):
    """The element type of a pointer into memory of another type; ``key`` is its :meth:`TypeTable.key`."""

    key: object
    type: object

    def __eq__(self, other):
        return isinstance(other, View) and self.key == other.key

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(self.key)


@dataclass(frozen=True)
class Buffer:
    """A runtime-sized storage buffer.

    ``spelling`` is the structured buffer type it is or can be declared as, and ``layout`` its ``@buffer_layout``.
    """

    element: A.TypeNode
    spelling: str = "RWStructuredBuffer"
    layout: tuple = ()


@dataclass(frozen=True, eq=False)
class Place:
    """The part of the variable ``root`` that ``path`` designates.

    ``space`` is ``global`` for a variable every function can name, ``entry`` for a buffer parameter or a workgroup
    variable of an entry point, ``constant`` for the object of a ``constant T&`` parameter, and ``local`` for a
    function's own storage. ``path`` holds ``(INDEX, terms)``,
    ``(MEMBER, name)`` and ``(SWIZZLE, components)`` steps; ``terms`` are ``(sign, term)`` pairs whose sum is the
    index, each term an expression, a :class:`Slot`, an :class:`Element`, a :class:`Step`, a :class:`Choice` or a :class:`Scaled` sum.
    Memory that a pointer to another type reaches (:mod:`.memory_views`) has the path ``(VIEW, view)``, the index of
    the byte the view starts at, the index of its element, and the path inside the element. ``derived`` says that a
    pointer variable or a lowered parameter led there.

    A pointer that may point into several memories has the names of them as ``members`` (``None`` stands for a null
    pointer), ``root`` names them together, and ``which`` is the index that tells the memory, 0 for none. The space
    ``null`` is what a pointer that is always null points at.
    """

    root: str
    space: str
    path: tuple = ()
    type: object = None
    derived: bool = False
    members: tuple = ()
    which: tuple = ()

    @property
    def shape(self):
        return tuple((k, None if k == INDEX else v) for k, v in self.path)

    @property
    def indices(self):
        inner = [value for kind, value in self.path if kind == INDEX]
        return [self.which, *inner] if self.members else inner

    @property
    def viewed(self):
        return bool(self.path) and self.path[0][0] == VIEW

    def with_indices(self, indices):
        remaining = iter(indices)
        which = next(remaining) if self.members else ()
        path = tuple((k, next(remaining) if k == INDEX else v) for k, v in self.path)
        return replace(self, path=path, derived=True, which=which)

    def extended(self, kind, value, value_type):
        return replace(self, path=(*self.path, (kind, value)), type=value_type)

    def advanced(self, terms):
        """This place moved by ``terms`` elements, or ``None`` where no array holds the neighbours."""
        if self.space == NULL:
            return self
        if self.path and self.path[-1][0] == INDEX:
            moved = (INDEX, (*self.path[-1][1], *terms))
            return replace(self, path=(*self.path[:-1], moved))
        return self if all(is_zero_literal(term) for _, term in terms) else None

    def same_memory(self, other):
        return (self.root, self.space, self.shape) == (
            other.root,
            other.space,
            other.shape,
        )


def null_place(pointee):
    """What a pointer to ``pointee`` that is always null points at."""
    return Place("", NULL, (), pointee, True)


def literal_int(node):
    """The value of an integer literal (``4``, ``0u``) or an array size, or ``None``."""
    value = node.value if isinstance(node, A.LiteralNode) else node
    if isinstance(value, (bool, float)) or not isinstance(value, (int, str)):
        return None
    try:
        return int(str(value).rstrip("uUlL"), 0)
    except ValueError:
        return None


def is_zero_literal(term) -> bool:
    """Whether an index term is the literal zero."""
    if isinstance(term, Scaled):
        return all(is_zero_literal(inner) for _, inner in term.terms)
    return literal_int(term) == 0


def _names(values):
    return {str(value).lower() for value in values or []}


def pointee_type(declaration, type_field):
    """The type a pointer declaration (``T* p``, ``p: ptr<T>``) points at; ``None`` for others and buffers."""
    declared = getattr(declaration, type_field, None)
    if isinstance(declared, A.PointerType):
        if "buffer" in _names(getattr(declaration, "qualifiers", None)):
            return None
        return declared.pointee_type
    if isinstance(declared, A.NamedType) and declared.name == "ptr":
        arguments = declared.generic_args
        if len(arguments) == 1 and isinstance(arguments[0], A.TypeNode):
            return arguments[0]
    return None


def pointer_array(declaration):
    """The type the elements of a local array of pointers (``T* p[8]``) point at, or ``None``."""
    declared = getattr(declaration, "var_type", None)
    if not isinstance(declared, A.ArrayType):
        return None
    return pointee_type(SimpleNamespace(element=declared.element_type), "element")


def array_elements(node):
    """The expressions that the initializer ``node`` of a pointer array gives its elements."""
    return list(node.elements) if isinstance(node, A.ArrayLiteralNode) else []


def storage_buffer(declaration, type_field, entry_parameter=False):
    """The :class:`Buffer` ``declaration`` binds, or ``None``.

    That is ``buffer T* name``, a structured buffer, and for an entry point's parameter also ``T* name`` and
    ``var<storage> name: array<T>``.
    """
    declared = getattr(declaration, type_field, None)
    layout = tuple(
        attribute
        for attribute in getattr(declaration, "attributes", None) or []
        if attribute.name == "buffer_layout"
    )
    if isinstance(declared, A.PointerType):
        qualifiers = _names(getattr(declaration, "qualifiers", None))
        if _WORKGROUP & {*qualifiers, str(declared.address_space).lower()}:
            return None
        if entry_parameter or "buffer" in qualifiers:
            read_only = qualifiers & {"readonly", "const", "constant"}
            return Buffer(
                declared.pointee_type,
                "StructuredBuffer" if read_only else "RWStructuredBuffer",
                layout,
            )
        return None
    if isinstance(declared, A.NamedType):
        arguments = declared.generic_args
        if (
            declared.name in STRUCTURED_BUFFER_TYPE_NAMES
            and len(arguments) == 1
            and isinstance(arguments[0], A.TypeNode)
        ):
            return Buffer(arguments[0], declared.name, layout)
        return None
    if entry_parameter and isinstance(declared, A.ArrayType) and declared.size is None:
        access = _names(getattr(declaration, "resource_qualifiers", None))
        if "storage" in access:
            read_only = "read" in access and "read_write" not in access
            return Buffer(
                declared.element_type,
                "StructuredBuffer" if read_only else "RWStructuredBuffer",
                layout,
            )
    return None


_SCALAR_NAMES = {
    ("f", 16): "float16",
    ("f", 32): "float",
    ("f", 64): "double",
    **{("i", bits): f"int{bits}" for bits in (8, 16, 64)},
    **{("u", bits): f"uint{bits}" for bits in (8, 16, 64)},
    ("i", 32): "int",
    ("u", 32): "uint",
}


class TypeTable:
    """Types of members and elements of ``program``'s values."""

    def __init__(self, program):
        self.structs = {}
        for struct in iter_structs(program):
            self.structs.setdefault(
                struct.name,
                {
                    member.name: (
                        getattr(member, "member_type", None)
                        or getattr(member, "var_type", None)
                    )
                    for member in getattr(struct, "members", None) or []
                },
            )

    def member(self, value_type, name):
        members = self.structs.get(getattr(value_type, "name", None))
        if members is not None:
            return members.get(name)
        vector = type_from_node(value_type)
        if vector is None or vector.lanes == 1 or len(str(name)) != 1:
            return None
        scalar = _SCALAR_NAMES.get((vector.kind, vector.bits))
        return A.PrimitiveType(scalar) if scalar else None

    @staticmethod
    def element(value_type):
        if isinstance(value_type, Buffer):
            return value_type.element
        return getattr(value_type, "element_type", None)

    @staticmethod
    def is_array(value_type):
        return isinstance(value_type, (Buffer, A.ArrayType))

    def same(self, left, right):
        """Whether two types are one type; an unknown type matches, since C converts pointers only by a cast."""
        return left is None or right is None or self.key(left) == self.key(right)

    def key(self, value_type):
        if isinstance(value_type, Buffer):
            layout = [repr(getattr(a, "arguments", None)) for a in value_type.layout]
            return (value_type.spelling, self.key(value_type.element), *layout)
        value = type_from_node(value_type)
        if value is not None:
            return value
        if isinstance(value_type, A.ArrayType):
            size = literal_int(value_type.size)
            return (
                INDEX,
                self.key(value_type.element_type),
                str(value_type.size) if size is None else str(size),
            )
        if isinstance(value_type, A.NamedType) and not value_type.generic_args:
            return value_type.name
        return repr(value_type)


def memory_parameter_kind(parameter, structured_parameters):
    """How a helper's ``parameter`` receives memory, or ``None`` when it takes a value.

    ``pointer`` is a pointer, ``handle`` a structured buffer (with ``structured_parameters``, for the targets that
    pass none to functions), ``unsized`` an array without a size and ``reference`` an ``inout`` parameter in device,
    threadgroup or constant memory. The space of an array of pointers is the one they point into, not the array's own.
    """
    if pointee_type(parameter, "param_type") is not None:
        return "pointer"
    declared = parameter.param_type
    if isinstance(declared, A.ArrayType) and declared.size is None:
        return "unsized"
    if isinstance(declared, A.NamedType) and storage_buffer(parameter, "param_type"):
        return "handle" if structured_parameters else None
    qualifiers = _names(parameter.qualifiers)
    in_space = "inout" in qualifiers and qualifiers & _REFERENCE_SPACES
    if in_space and not _holds_pointers(declared):
        return "reference"
    return None


def _holds_pointers(declared):
    while isinstance(declared, A.ArrayType):
        declared = declared.element_type
    return isinstance(declared, A.PointerType)


def _is_constant_reference(declared):
    """Whether ``declared`` is ``constant T&``, a uniform object or an element of a buffer."""
    return (
        isinstance(declared, A.ReferenceType)
        and str(declared.address_space or "").lower() == "constant"
    )


def root_name(node):
    """The variable the l-value ``node`` designates part of, or ``None``."""
    while not isinstance(node, A.IdentifierNode):
        if isinstance(node, A.ArrayAccessNode):
            node = node.array_expr
        elif isinstance(node, A.MemberAccessNode):
            node = node.object_expr
        elif isinstance(node, A.SwizzleNode):
            node = node.vector_expr
        else:
            return None
    return node.name


def writes_to(function, names):
    """Whether ``function`` assigns to the variables ``names`` or parts of them, or steps one."""
    return any(
        root_name(node.target if isinstance(node, A.AssignmentNode) else node.operand)
        in names
        for node in function_body_nodes(function)
        if isinstance(node, A.AssignmentNode)
        or (isinstance(node, A.UnaryOpNode) and node.operator in _INCREMENTS)
    )


def changes_atomically(function, names):
    """Whether ``function`` hands one of the variables ``names``, or a part of it, to an atomic function."""
    return any(
        str(call_name(node) or "").startswith("atomic")
        and any(
            root_name(
                argument.operand
                if isinstance(argument, A.UnaryOpNode) and argument.operator == "&"
                else argument
            )
            in names
            for argument in node.arguments or []
        )
        for node in function_body_nodes(function)
        if isinstance(node, A.FunctionCallNode)
    )


class FunctionMemory:
    """The pointers, buffers and storage one function declares, and how it uses its pointers."""

    def __init__(self, function, entry, structured_parameters, native_pointers=False):
        self.function = function
        self.entry = entry
        self.parameters = list(function.parameters or [])
        self.nodes = list(function_body_nodes(function))
        self.reinterprets = any(
            isinstance(node, A.PointerReinterpretNode) for node in self.nodes
        )
        # Memory parameters: index -> "pointer", "handle", "unsized" or "reference".
        self.kinds = {}
        self.pointers = {}  # Pointer variable -> pointee type.
        self.storage = (
            {}
        )  # Other variable -> (space, type); a type of None is not known.
        self.workgroup_locals = {}
        self.constants = (
            {}
        )  # Variable -> whether each of its declarations is ``const``.
        self.arrays = {}  # The pointer variables that are arrays -> the array types.
        self.definitions = {}  # Pointer variable -> the expressions assigned to it.
        self.stepped = set()
        self.references = set()  # The pointer parameters passed by reference.
        self._mixed = set()
        for index, parameter in enumerate(self.parameters):
            self._declare_parameter(index, parameter, structured_parameters)
        # Reuse the body order for each pointer and specialization. A retry
        # that renames variables discards this function's entire snapshot.
        self.identifiers = {}
        self.calls = []
        locals_by_name = {}
        for node in self.nodes:
            if isinstance(node, A.VariableNode):
                self._declare_local(node)
                if native_pointers:
                    locals_by_name.setdefault(node.name, []).append(node)
            elif isinstance(node, A.IdentifierNode):
                self.identifiers.setdefault(node.name, []).append(node)
            elif isinstance(node, A.FunctionCallNode):
                self.calls.append(node)
        for node in self.nodes:
            self._note_writes(node)
        for name in self._mixed:
            self.pointers.pop(name, None)
            self.storage[name] = ("mixed", None)
        self.parents = {}
        for node in (function.body, *self.nodes):
            if isinstance(node, A.ASTNode):
                for child in node.child_nodes():
                    self.parents.setdefault(id(child), node)
        if native_pointers:
            for name in list(self.pointers):
                if self._is_native_pointer(name, locals_by_name.get(name, ())):
                    del self.pointers[name]
                    self.storage[name] = ("value", None)

    @property
    def declared(self):
        return {*self.pointers, *self.storage}

    def _is_native_pointer(self, name, declarations):
        """Whether the pointer local ``name`` is one WGSL declares: ``let name = &place;``, then only ``*name``.

        The WGSL generator takes the address of a variable, but not of an entry point's buffer parameter, and declares
        no ``ptr<T>``, whose spelling names no address space.
        """
        if len(declarations) != 1 or name in self.stepped:
            return False
        if not isinstance(declarations[0].var_type, A.PointerType):
            return False
        address = declarations[0].initial_value
        if not (isinstance(address, A.UnaryOpNode) and address.operator == "&"):
            return False
        space, _type = self.storage.get(root_name(address.operand), ("", None))
        if space in ("entry", "constant"):
            return False
        return all(
            isinstance(parent, A.UnaryOpNode)
            and parent.operator == "*"
            and not self._passes_a_part(parent)
            for parent in (
                self.parents.get(id(node)) for node in self.identifiers.get(name, ())
            )
        )

    def _passes_a_part(self, place):
        """Whether a member or element of ``place`` goes to a function, which may take an array as a pointer."""
        parent = self.parents.get(id(place))
        whole = True
        while isinstance(parent, (A.MemberAccessNode, A.ArrayAccessNode)):
            whole, parent = False, self.parents.get(id(parent))
        if isinstance(parent, A.UnaryOpNode) and parent.operator == "&":
            return True
        return isinstance(parent, A.FunctionCallNode) and not whole

    def _declare_parameter(self, index, parameter, structured_parameters):
        name, declared = parameter.name, parameter.param_type
        buffer = storage_buffer(parameter, "param_type", self.entry)
        if _is_constant_reference(declared):
            self.storage[name] = ("constant", declared.referenced_type)
            return
        if self.entry:
            self.storage[name] = (
                ("value", None) if buffer is None else ("entry", buffer)
            )
            return
        kind = memory_parameter_kind(parameter, structured_parameters)
        if kind is not None:
            self.kinds[index] = kind
        if kind == "pointer":
            self.pointers[name] = pointee_type(parameter, "param_type")
            if _names(parameter.qualifiers) & {"inout", "out"}:
                self.references.add(name)
        elif buffer is not None:
            self.storage[name] = ("entry", buffer)
        else:
            if isinstance(declared, A.ReferenceType):
                declared = declared.referenced_type
            self.storage[name] = ("local", declared)

    def _declare_local(self, node):
        pointee = pointee_type(node, "var_type")
        name = node.name
        qualifiers = _names(node.qualifiers) | _names(
            getattr(node, "address_space_qualifiers", None)
        )
        if pointee is None and pointer_array(node) is not None:
            pointee = pointer_array(node)
            self.arrays[name] = node.var_type
        if pointee is not None:
            known = self.pointers.setdefault(name, pointee)
            if name in self.storage or repr(known) != repr(pointee):
                self._mixed.add(name)
            if name in self.arrays:
                self.definitions.setdefault(name, []).extend(
                    array_elements(node.initial_value)
                )
            elif node.initial_value is not None:
                self.definitions.setdefault(name, []).append(node.initial_value)
            return
        workgroup = bool(qualifiers & _WORKGROUP)
        entry = ("entry" if workgroup else "local", node.var_type)
        known = self.storage.setdefault(name, entry)
        if name in self.pointers:
            self._mixed.add(name)
        elif known is not entry and repr(known) != repr(entry):
            self.storage[name] = ("mixed", None)
        elif workgroup:
            self.workgroup_locals[name] = node
        self.constants.setdefault(name, True)
        self.constants[name] &= "const" in qualifiers

    def _note_writes(self, node):
        if isinstance(node, A.AssignmentNode):
            target = node.target
            if isinstance(target, A.ArrayAccessNode):
                element = target.array_expr
                if getattr(element, "name", None) in self.arrays:
                    target = element
            name = getattr(target, "name", None)
            if isinstance(target, A.IdentifierNode) and name in self.pointers:
                if node.operator == "=":
                    self.definitions.setdefault(name, []).append(node.value)
                else:
                    self.stepped.add(name)
        elif isinstance(node, A.UnaryOpNode) and node.operator in _INCREMENTS:
            operand = node.operand
            if isinstance(operand, A.ArrayAccessNode):
                operand = operand.array_expr
                if getattr(operand, "name", None) not in self.arrays:
                    return
            if isinstance(operand, A.IdentifierNode):
                self.stepped.add(operand.name)
