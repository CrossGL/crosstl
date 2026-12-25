"""Arrays of arrays for WebGL 2, whose GLSL ES 3.00 has arrays of one dimension only (ESSL 3.00 section 4.1.9).

:func:`wrap_nested_arrays` makes the inner array the one member of a structure, which GLSL ES 3.00 allows as an
element:

.. code-block:: glsl

    struct cgl_array_float_3 { float items[3]; };
    cgl_array_float_3 a[2];     // float a[2][3];
    a[i].items[j] = 1.0;        // a[i][j] = 1.0;
    float b[3] = a[1].items;    // float b[3] = a[1];

A structure and an array both have the alignment of their element rounded up to that of a ``vec4`` in a ``std140``
block, and an array already has a multiple of that as its size, so a uniform block keeps its layout.

An initializer list and an array constructor get the structure's constructor around each inner array. The program stays as it is, and the
generator refuses it, when some type cannot be written so: an array of arrays of samplers, one in a stage's interface,
with a size that is not known, or in an expression whose type cannot be inferred.
"""

from __future__ import annotations

from .. import ast as A
from .array_values import (
    _integer_constants,
    array_constructor_dimensions,
    type_from_spelling,
)
from .declared_types import _nodes
from .helpers import HELPER_MARK
from .hub_types import call_name
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker, program_stages
from .type_aliases import type_constructor_name

__all__ = ["wrap_nested_arrays"]

_MARK = "webgl_nested_arrays"
_PREFIX = "cgl_array_"
_MEMBER = "items"
_OPAQUE = ("sampler", "texture", "image", "buffer")


class _Unwrapped(Exception):
    """The program has an array of arrays that cannot be written as an array of structures."""


def _is_nested(node):
    return isinstance(node, A.ArrayType) and isinstance(node.element_type, A.ArrayType)


def _is_zero(node):
    return isinstance(node, A.LiteralNode) and node.value in (0, "0", "0.0")


class _NestedArrays(ScopedWalker):
    """Finds the expressions to change while the declared types are still the source's."""

    def __init__(self, program):
        super().__init__(program)
        self.sizes = _integer_constants(program)
        self.names = {}
        self.wrappers = []
        self.inner = set()
        self.lists = []
        self.constructors = []
        self.seen_lists = set()
        self.return_type = None
        self.taken = {
            str(node.name)
            for node in _nodes(program)
            if isinstance(getattr(node, "name", None), str)
        }

    # Types ----------------------------------------------------------------------------------------------------
    def wrapper(self, inner):
        """The name of the structure that holds the array type ``inner``."""
        size = getattr(inner.size, "value", inner.size)
        if isinstance(inner.size, A.IdentifierNode):
            size = self.sizes.get(inner.size.name)
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise _Unwrapped
        element = inner.element_type
        if isinstance(element, A.ArrayType):
            element = A.NamedType(self.wrapper(element))
        spelling = type_constructor_name(element)
        if spelling is None or spelling.lstrip("iu").startswith(_OPAQUE):
            raise _Unwrapped
        key = (spelling, size)
        if key not in self.names:
            name = base = f"{_PREFIX}{spelling.removeprefix(_PREFIX)}_{size}"
            count = 1
            while name in self.taken:
                count += 1
                name = f"{base}_{count}"
            self.taken.add(name)
            self.names[key] = name
            struct = A.StructNode(
                name, [A.StructMemberNode(_MEMBER, A.ArrayType(element, size))]
            )
            struct.annotations[HELPER_MARK] = _MARK
            self.wrappers.append((struct, getattr(element, "name", None)))
        return self.names[key]

    @staticmethod
    def constructed_type(expr):
        """The type of the array constructor call ``float[2][3](...)``, or ``None``."""
        shape = array_constructor_dimensions(expr)
        if shape is None:
            return None
        return A.ArrayType(type_from_spelling(shape[0]), shape[1])

    def type_of(self, expr):
        """The declared type of ``expr`` when it is an array or a structure, or ``None`` for a plain value."""
        if isinstance(expr, A.FunctionCallNode):
            constructed = self.constructed_type(expr)
            if constructed is not None:
                return constructed
            name = call_name(expr)
            if name in self.scope.structs:
                return A.NamedType(name)
            return self.scope.functions.get(name)
        if isinstance(expr, A.TernaryOpNode):
            return self.type_of(expr.true_expr) or self.type_of(expr.false_expr)
        if isinstance(expr, A.AssignmentNode):
            return self.type_of(expr.target)
        if isinstance(expr, A.ArrayAccessNode):
            array = self.type_of(expr.array_expr)
            if isinstance(array, A.ArrayType):
                return array.element_type
        if isinstance(expr, A.MemberAccessNode):
            members = self.scope.structs.get(
                getattr(self.type_of(expr.object_expr), "name", None)
            )
            if members is not None:
                return members.get(expr.member)
        return self.scope.node_type(expr)

    # Expressions ----------------------------------------------------------------------------------------------
    def run_declarations(self):
        for constant in getattr(self.program, "constants", None) or []:
            self._walk(constant.value)
            self.value(constant.value, constant.const_type)
        variables = list(getattr(self.program, "global_variables", None) or [])
        for stage in program_stages(self.program):
            variables.extend(getattr(stage, "local_variables", None) or [])
        for variable in variables:
            if isinstance(variable, A.VariableNode):
                self._walk(variable.initial_value)
                self.value(variable.initial_value, variable.var_type)

    def run(self, function, stage):
        self.return_type = function.return_type
        super().run(function, stage)

    def _walk(self, node):
        constructed = (
            self.constructed_type(node)
            if isinstance(node, A.FunctionCallNode)
            else None
        )
        if constructed is not None:
            # Its callee, ``float`` indexed with 2 and with 3, is not a value.
            for argument in node.arguments:
                self._walk(argument)
            if _is_nested(constructed):
                self.constructors.append(
                    (node, self.wrapper(constructed.element_type), constructed.size)
                )
            return
        super()._walk(node)
        if isinstance(node, A.VariableNode):
            self.value(node.initial_value, node.var_type)

    def visit(self, node):
        if isinstance(node, A.ArrayAccessNode):
            array = self.type_of(node.array_expr)
            if array is None and self.scope.infer(node.array_expr) is None:
                raise _Unwrapped
            if _is_nested(array):
                self.inner.add(id(node))
        elif isinstance(node, A.AssignmentNode):
            self.value(node.value, self.type_of(node.target))
        elif isinstance(node, A.ReturnNode):
            self.value(node.value, self.return_type)
        elif isinstance(node, A.ConstructorNode):
            self.members(node.arguments, node.constructor_type)
        elif isinstance(node, A.FunctionCallNode):
            self.call(node)

    def call(self, node):
        name = call_name(node)
        if name in self.scope.structs:
            self.members(node.arguments, A.NamedType(name))

    def members(self, values, declared):
        members = self.scope.structs.get(getattr(declared, "name", None))
        if members is not None:
            for value, member in zip(values or [], members.values()):
                self.value(value, member)

    def value(self, value, declared):
        """Note where the initializer list ``value`` of a ``declared`` needs constructors."""
        if isinstance(value, A.TernaryOpNode):
            self.value(value.true_expr, declared)
            self.value(value.false_expr, declared)
        if not isinstance(value, A.ArrayLiteralNode) or declared is None:
            return
        self.seen_lists.add(id(value))
        if isinstance(declared, A.ArrayType):
            for element in value.elements:
                self.value(element, declared.element_type)
            if _is_nested(declared):
                self.lists.append((value, self.wrapper(declared.element_type)))
        else:
            self.members(value.elements, declared)

    # The change -----------------------------------------------------------------------------------------------
    def apply(self, nodes):
        for node in nodes:
            for field, key in child_slot_list(node):
                child = get_child(node, field, key)
                if id(child) in self.inner:
                    set_child(node, field, key, A.MemberAccessNode(child, _MEMBER))
        for value, name in self.lists:
            value.elements[:] = [call(name, [element]) for element in value.elements]
        for node, name, size in self.constructors:
            node.function = node.name = A.IdentifierNode(f"{name}[{size}]")
            # A single zero stands for the zero of the whole array, which a constructor without arguments is.
            zero = len(node.arguments) == 1 and _is_zero(node.arguments[0])
            node.arguments[:] = (
                [] if zero else [call(name, [value]) for value in node.arguments]
            )
        nested = [
            (node, self.wrapper(node.element_type))
            for node in nodes
            if _is_nested(node)
        ]
        for node, name in nested:
            node.element_type = A.NamedType(name)
        structs = self.program.structs
        for struct, element in self.wrappers:
            place = next(
                (
                    index + 1
                    for index, other in enumerate(structs)
                    if other.name == element
                ),
                0,
            )
            structs.insert(place, struct)


def _interfaces(program, nodes):
    """The declarations that pass values between stages, or that state a layout of their own."""
    for node in nodes:
        if isinstance(node, (A.StructMemberNode, A.ParameterNode)):
            if node.attributes or getattr(node, "semantic", None):
                yield getattr(node, "member_type", None) or node.param_type


def wrap_nested_arrays(program, target) -> None:
    """Write the arrays of arrays of ``program`` as arrays of structures, for WebGL."""
    if str(target or "").lower() != "webgl" or not isinstance(program, A.ShaderNode):
        return
    nodes = list(_nodes(program))
    if not any(map(_is_nested, nodes)):
        return
    walker = _NestedArrays(program)
    try:
        if any(map(_is_nested, _interfaces(program, nodes))):
            return
        walker.run_declarations()
        walker.run_program()
        for node in nodes:
            if _is_nested(node):
                walker.wrapper(node.element_type)
            if (
                isinstance(node, A.ArrayLiteralNode)
                and id(node) not in walker.seen_lists
            ):
                return
    except _Unwrapped:
        return
    walker.apply(nodes)
