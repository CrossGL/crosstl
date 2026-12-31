"""Structured buffers whose element is an array, for targets that cannot name an array type in a template argument.

``StructuredBuffer<vec2[2]>``, which a rust-gpu ``&[[Vec2; 2]]`` is read as, holds rows of two vectors. MSL and CUDA C++
declare a buffer as a pointer to its element, and neither has a pointer declarator for an unnamed array element that the
generators write. :func:`wrap_array_elements` gives the element a structure,

    struct cgl_elements_vec2_2 { vec2[2] elements; };
    StructuredBuffer<cgl_elements_vec2_2> rows;

and reads ``rows[i]`` as ``rows[i].elements``. The structure has the size, the alignment and the stride of the array in
every layout CrossGL has except std140, which no structured buffer uses.

A pointer to arrays, ``ptr<int[6]>``, is what C's ``int (*rows)[6]`` is read as. Every target writes a pointer to a
structure, so a program with one gets the structures on every target, in the buffers its pointers point to as well.
"""

from __future__ import annotations

import re
from collections import Counter

from .. import ast as A
from .declared_types import _nodes
from .hub_types import buffer_value_type, call_name
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["TARGETS", "wrap_array_elements"]

TARGETS = frozenset({"metal", "cuda", "hip", "opencl", "rust"})
_BUFFERS = frozenset({"StructuredBuffer", "RWStructuredBuffer"})
_POINTER = "ptr"
_MEMBER = "elements"
_SCALARS = {"i32": "int", "u32": "uint", "f32": "float", "f64": "double"}


def _is_array(type_node) -> bool:
    return isinstance(type_node, A.ArrayType) and isinstance(type_node.size, A.ASTNode)


def _sized_by_text(type_node) -> bool:
    return isinstance(type_node, A.ArrayType) and isinstance(type_node.size, (str, int))


def _holds_arrays(type_node, sized_by_text=False) -> bool:
    """Whether ``type_node`` is such a buffer or pointer. An array whose size is text is not one without
    ``sized_by_text``, as OpenCL C's ``float8`` has this form too."""
    arguments = getattr(type_node, "generic_args", None) or ()
    return (
        isinstance(type_node, A.NamedType)
        and type_node.name in _BUFFERS | {_POINTER}
        and len(arguments) == 1
        and (
            _is_array(arguments[0]) or (sized_by_text and _sized_by_text(arguments[0]))
        )
    )


def _bound_rows(functions):
    """The types ``T[][N]`` of the buffers that an entry point takes as parameters."""
    return [
        parameter.param_type
        for function in functions
        for parameter in function.parameters or []
        if "storage" in (getattr(parameter, "resource_qualifiers", None) or ())
        and isinstance(parameter.param_type, A.ArrayType)
        and parameter.param_type.size is None
        and isinstance(parameter.param_type.element_type, A.ArrayType)
        and parameter.param_type.element_type.size is not None
    ]


def _is_narrow(type_node) -> bool:
    """Whether the scalars of the buffer's arrays have 8 or 16 bits."""
    while isinstance(type_node, A.ArrayType) or _holds_arrays(type_node, True):
        row = isinstance(type_node, A.ArrayType)
        type_node = type_node.element_type if row else type_node.generic_args[0]
    value = buffer_value_type(type_node)
    return value is not None and value.kind != "b" and value.bits < 32


def _with_size_nodes(type_node):
    """``type_node`` with the extents that an entry point's parameter spells as text as expressions."""
    if not isinstance(type_node, A.ArrayType):
        return type_node
    size = type_node.size
    if isinstance(size, (int, str)):
        text = str(size)
        size = (
            A.LiteralNode(int(text), A.PrimitiveType("int"))
            if text.isdigit()
            else A.IdentifierNode(text)
        )
    return A.ArrayType(_with_size_nodes(type_node.element_type), size)


class ArrayRowPointerUnsupportedError(ValueError):
    """An array that a function takes a pointer to the rows of, and that the program uses whole as well."""

    project_diagnostic_code = "project.translate.array-pointer-unsupported"

    def __init__(self, name):
        self.missing_capabilities = ("source.pointer-to-array",)
        super().__init__(
            f"A function takes a pointer to the rows of the array '{name}', which the program also uses as a whole; "
            "CrossTL gives the rows of such an array a structure and can only index it"
        )


class _PassedArrays(ScopedWalker):
    """The arrays of arrays that a program declares and passes to functions that take a pointer to arrays."""

    def __init__(self, program, functions, constructs):
        super().__init__(program)
        self.constructs = constructs
        # The types of the constructors, which :func:`wrap_array_elements` names.
        self.structures = []
        self.takers = {}
        for function in functions:
            positions = {
                index: _spelled(parameter.param_type.generic_args[0])
                for index, parameter in enumerate(function.parameters or [])
                if _holds_arrays(parameter.param_type)
                and parameter.param_type.name == _POINTER
            }
            if positions:
                self.takers.setdefault(function.name, {}).update(positions)
        self.types, self.names, self.uses, self.declared = {}, {}, Counter(), []
        for variable in program.global_variables or []:
            if isinstance(variable, A.VariableNode):
                self.declared.append(variable)

    def visit_declaration(self, node):
        self.declared.append(node)

    def visit(self, node):
        if isinstance(node, A.IdentifierNode):
            self.uses[id(self.scope.lookup(node.name))] += 1
        elif isinstance(node, A.ArrayAccessNode):
            self._indexed(node.array_expr)
        elif isinstance(node, A.FunctionCallNode):
            for index, row in self.takers.get(call_name(node), {}).items():
                if index < len(node.arguments):
                    self._passed(node.arguments[index], row)

    def _indexed(self, node):
        if isinstance(node, A.IdentifierNode):
            self.uses[id(self.scope.lookup(node.name))] -= 1

    def _passed(self, argument, row):
        if isinstance(argument, A.BinaryOpNode):
            argument = argument.left
        if not isinstance(argument, A.IdentifierNode):
            return
        declared = self.scope.lookup(argument.name)
        if (
            isinstance(declared, A.ArrayType)
            and declared.size is not None
            and isinstance(declared.element_type, A.ArrayType)
            and _spelled(declared.element_type) == row
        ):
            self._indexed(argument)
            self.types[id(declared)] = declared
            self.names[id(declared)] = argument.name

    def find(self):
        """The types of the arrays, whose initializers give each row the structure."""
        self.run_program()
        for key, name in self.names.items():
            if self.uses[key]:
                raise ArrayRowPointerUnsupportedError(name)
        found = dict.fromkeys(self.types)
        for variable in self.declared:
            if id(variable.var_type) not in self.types:
                continue
            found.pop(id(variable.var_type), None)
            value = getattr(variable, "initial_value", None)
            if value is None:
                continue
            if not isinstance(value, A.ArrayLiteralNode):
                raise ArrayRowPointerUnsupportedError(variable.name)
            # A structure's braces are those of its array, in the braces of the structure; Mojo has constructors only.
            structure = A.NamedType(_spelled(variable.var_type.element_type))
            value.elements = [
                (
                    A.ConstructorNode(structure, [row])
                    if self.constructs
                    else A.ArrayLiteralNode([row])
                )
                for row in value.elements
            ]
            self.structures.append(structure)
        for key in found:
            raise ArrayRowPointerUnsupportedError(self.names[key])
        return list(self.types.values())


class _ElementWalker(ScopedWalker):
    def __init__(self, program, types, target):
        super().__init__(program)
        self.target = target
        self.types = {id(type_node) for type_node in types}

    def _walk(self, node):
        super()._walk(node)
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if self._reads_element(child):
                set_child(node, field, key, A.MemberAccessNode(child, _MEMBER))
            elif (
                self.target == "rust"
                and isinstance(child, A.FunctionCallNode)
                and call_name(child) == "buffer_store"
                and len(child.arguments) == 3
                and self._wrapped(child.arguments[0])
                and (
                    isinstance(node, A.ExpressionStatementNode)
                    or isinstance(getattr(node, field), list)
                )
            ):
                # Rust writes the store as an indexed assignment. Its value is
                # an array, so the destination must name the wrapper's field too.
                buffer, index, value = child.arguments
                place = A.MemberAccessNode(A.ArrayAccessNode(buffer, index), _MEMBER)
                set_child(node, field, key, A.AssignmentNode(place, value))

    def _reads_element(self, node) -> bool:
        if isinstance(node, A.ArrayAccessNode):
            buffer = node.array_expr
        elif (
            isinstance(node, A.FunctionCallNode)
            and getattr(node.function, "name", node.function) == "buffer_load"
            and len(node.arguments) == 2
        ):
            buffer = node.arguments[0]
        else:
            return False
        return self._wrapped(buffer)

    def _wrapped(self, buffer):
        if isinstance(buffer, A.IdentifierNode):
            declared = self.scope.lookup(buffer.name)
        elif isinstance(buffer, (A.MemberAccessNode, A.PointerAccessNode)):
            declared = self.scope.node_type(buffer)
        else:
            return False
        return id(declared) in self.types


def wrap_array_elements(program, target) -> None:
    """Give each array element of a structured buffer a structure, in place, for the targets that need it."""
    if not isinstance(program, A.ShaderNode):
        return
    target = str(target or "").lower()
    # Keep candidate buffers in declaration order. A later pointer to an
    # array makes even earlier rows with textual extents need a wrapper.
    types, functions = [], []
    for node in _nodes(program):
        if isinstance(node, A.NamedType) and _holds_arrays(node, True):
            types.append(node)
        if isinstance(node, A.FunctionNode):
            functions.append(node)
    pointed = any(
        node.name == _POINTER and _is_array(node.generic_args[0]) for node in types
    )
    if not pointed and target not in ("opencl", "rust", "wgsl"):
        types = [node for node in types if _is_array(node.generic_args[0])]
    if pointed or target != "metal":
        # Metal output writes ``device array<T, N>*`` for these.
        types += _bound_rows(functions)
    structures = []
    if pointed:
        passed = _PassedArrays(program, functions, target == "mojo")
        types += passed.find()
        structures = passed.structures
    if target not in TARGETS and not pointed:
        # WGSL output gives the 8- and 16-bit members of a structure 32 bits.
        if target != "wgsl" or not any(map(_is_narrow, types)):
            return
    if not types:
        return
    _ElementWalker(program, types, target).run_program()
    names = {getattr(struct, "name", None) for struct in program.structs}
    declared = {}
    for buffer in types:
        row = isinstance(buffer, A.ArrayType)
        element = buffer.element_type if row else buffer.generic_args[0]
        element = _with_size_nodes(element)
        key = _spelled(element)
        if key not in declared:
            stem = "cgl_elements_" + key
            name = stem
            while name in names:
                name += "_"
            names.add(name)
            declared[key] = name
            structure = A.StructNode(name, [A.StructMemberNode(_MEMBER, element)])
            program.structs.insert(_first_holder(program, buffer), structure)
        if row:
            buffer.element_type = A.NamedType(declared[key])
        else:
            buffer.generic_args[0] = A.NamedType(declared[key])
    for structure in structures:
        structure.name = declared[structure.name]


def _first_holder(program, type_node) -> int:
    """The place in ``program.structs`` before the structure with a member of ``type_node``, or the end."""
    for index, struct in enumerate(program.structs):
        if any(
            type_node is node
            for member in getattr(struct, "members", None) or []
            for node in _nodes(getattr(member, "member_type", None))
        ):
            return index
    return len(program.structs)


def _spelled(type_node) -> str:
    """A name fragment for ``type_node``, such as ``vec2_2`` for ``vec2[2]``."""
    if isinstance(type_node, A.ArrayType):
        size = getattr(type_node.size, "value", None)
        size = getattr(type_node.size, "name", "n") if size is None else size
        return f"{_spelled(type_node.element_type)}_{size}"
    if isinstance(type_node, A.MatrixType):
        extents = f"{type_node.rows}x{type_node.cols}"
        return f"{_spelled(type_node.element_type)}{extents}"
    if isinstance(type_node, A.VectorType):
        return f"{_spelled(type_node.element_type)}{type_node.size}"
    name = str(getattr(type_node, "name", "") or "matrix")
    return re.sub(r"\W+", "_", _SCALARS[name] if name in _SCALARS else name)
