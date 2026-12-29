"""Constant array arguments of a Metal kernel as buffers.

``constant array<float, 3>& range [[buffer(1)]]`` and ``constant float (&range)[3] [[buffer(1)]]`` are the address of
three values that follow each other (MSL 4.0 section 5.3), exactly as ``constant float* range`` is. CrossGL kept such an
argument as an array, and the targets that wrote it as a uniform placed its elements 16 bytes apart, read other values
than the host wrote, or had no uniform of that form.

.. code-block:: c

    void k(constant float[3] range @buffer(1))     void k(StructuredBuffer<float> range @buffer(1))
    ... mix(range) + range[1]                      ... mix(range) + buffer_load(range, 1)
    float mix(in constant float[3] v)              float mix(constant float* v)

:func:`bind_constant_arrays` rewrites the arguments and the parameters of the functions that receive them. A use of the
whole array, such as a copy to a local variable, reads its elements one by one.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.hlsl_buffer_layout import BUFFER_LAYOUT_ATTRIBUTE
from .declaration_scopes import FreshNames
from .hub_types import iter_functions
from .memory_places import literal_int
from .rewrite import (
    call,
    child_slot_list,
    clone,
    get_child,
    iter_subtree_nodes,
    set_child,
)
from .scoped_walk import program_stages

__all__ = ["bind_constant_arrays"]

_HLSL = frozenset({"directx", "hlsl"})
# HLSL output declares such an argument as a structured buffer itself, and CUDA, HIP and Metal take the address.
_TARGETS = frozenset(
    {"slang", "spirv", "vulkan", "opengl", "webgl", "wgsl", "rust", "mojo", "opencl"}
)


def _is_constant_table(parameter):
    """Whether ``parameter`` is a constant array, or an array of such arrays."""
    return isinstance(parameter.param_type, A.ArrayType) and "constant" in (
        parameter.qualifiers or []
    )


def _is_constant_array(parameter):
    return _is_constant_table(parameter) and not isinstance(
        parameter.param_type.element_type, A.ArrayType
    )


def _is_constant_buffer(parameter):
    """Whether the reader has declared a constant array or pointer as a buffer already."""
    return getattr(parameter.param_type, "name", None) == "StructuredBuffer" and any(
        str(attribute.name).lower() == "constant"
        for attribute in parameter.attributes or []
    )


def _layout_marks(parameter):
    return [
        attribute
        for attribute in parameter.attributes or []
        if str(attribute.name).lower() == BUFFER_LAYOUT_ATTRIBUTE
    ]


def _count(array_type):
    return literal_int(getattr(array_type, "size", None))


class _Arguments:
    """Rewrites the uses of the arrays that one entry point after another binds."""

    def __init__(self, program):
        self.functions = {}
        for function in iter_functions(program):
            self.functions.setdefault(function.name, []).append(function)

    def entry(self, function):
        arrays, buffers = {}, {}
        for parameter in function.parameters or []:
            bound = any(
                str(attribute.name).lower() == "buffer"
                for attribute in parameter.attributes or []
            )
            if bound and _is_constant_array(parameter):
                arrays[parameter.name] = parameter.param_type
                element = parameter.param_type.element_type
                parameter.param_type = A.NamedType("StructuredBuffer", [element])
                parameter.qualifiers = [
                    value for value in parameter.qualifiers if value != "constant"
                ]
                parameter.attributes = [
                    *parameter.attributes,
                    A.AttributeNode("constant", []),
                ]
            elif bound and _is_constant_buffer(parameter):
                buffers[parameter.name] = None
        if buffers:
            self.receivers(function.body, buffers)
        if arrays:
            self.uses(function.body, arrays)

    def receivers(self, node, held):
        """Point the constant array parameters that the pointers or buffers named in ``held`` are passed to."""
        held = dict(held)
        for slot in child_slot_list(node):
            child = get_child(node, *slot)
            if isinstance(child, A.VariableNode):
                self.receivers(child, held)
                held.pop(child.name, None)
            elif isinstance(child, A.IdentifierNode):
                if child.name in held and not isinstance(node, A.ArrayAccessNode):
                    self._passes(node, slot)
            elif isinstance(child, A.ASTNode):
                self.receivers(child, held)

    def uses(self, node, arrays):
        arrays = dict(arrays)
        for slot in child_slot_list(node):
            child = get_child(node, *slot)
            if isinstance(child, A.VariableNode):
                self.uses(child, arrays)
                arrays.pop(child.name, None)  # A local variable of that name hides it.
                continue
            held = self._held(child, arrays)
            if held is not None:
                if not self._passes(node, slot):
                    set_child(node, *slot, self._elements(child, held))
                continue
            if isinstance(child, A.ArrayAccessNode):
                if self._held(child.array_expr, arrays) is not None:
                    self.uses(child, arrays)
                    loaded = call("buffer_load", [child.array_expr, child.index_expr])
                    set_child(node, *slot, loaded)
                    continue
            if isinstance(child, A.ASTNode):
                self.uses(child, arrays)

    @staticmethod
    def _held(node, arrays):
        return arrays.get(node.name) if isinstance(node, A.IdentifierNode) else None

    def _passes(self, node, slot):
        """Whether ``slot`` is the array of an access, or an argument whose parameter takes the array's address."""
        field, position = slot
        if isinstance(node, A.ArrayAccessNode):
            return field in ("array_expr", "array")
        if not isinstance(node, A.FunctionCallNode):
            return False
        if field in ("function", "name"):
            return True
        name = getattr(node.function, "name", node.function)
        passed = False
        for function in self.functions.get(name, []):
            parameters = function.parameters or []
            if position is None or position >= len(parameters):
                continue
            parameter = parameters[position]
            if _is_constant_array(parameter):
                self._point(parameter)
                self.receivers(function.body, {parameter.name: None})
            passed = passed or isinstance(parameter.param_type, A.PointerType)
        return passed

    @staticmethod
    def _point(parameter):
        parameter.param_type = A.PointerType(
            parameter.param_type.element_type, address_space="constant"
        )
        parameter.qualifiers = [
            value for value in parameter.qualifiers if value != "in"
        ]

    @staticmethod
    def _elements(node, held):
        count = _count(held)
        if count is None:
            return node
        return A.ArrayLiteralNode(
            [
                call(
                    "buffer_load",
                    [clone(node), A.LiteralNode(index, A.PrimitiveType("int"))],
                )
                for index in range(count)
            ]
        )


class _TableReceivers:
    """Tells the constant array parameters that a buffer reaches from those that are given a table of constants.

    HLSL output declares a constant array parameter as a structured buffer, and neither a ``static const`` table nor
    a member of a constant buffer is one. Such a parameter becomes an array that is passed by value. A function that
    is given both is copied for the tables.
    """

    def __init__(self, program):
        self.program = program
        self.functions = {}
        for function in iter_functions(program):
            self.functions.setdefault(function.name, []).append(function)
        self.entries = [
            stage.entry_point
            for stage in program_stages(program)
            if getattr(stage, "entry_point", None) is not None
        ]
        self.reached = set()
        self.has_layouts = (
            False  # Whether a function takes a buffer whose elements lie apart.
        )
        self.held = (
            {}
        )  # The argument positions that hold a buffer, by the id of the call.
        self.copies = {}
        self.names = FreshNames(program)

    def run(self):
        for entry in self.entries:
            buffers = {
                parameter.name: _layout_marks(parameter)
                for parameter in entry.parameters or []
                if _is_constant_table(parameter) or _is_constant_buffer(parameter)
            }
            self.follow(entry.body, buffers)
        functions = list(iter_functions(self.program))
        for function in functions:
            self.redirect(function)
        for function in functions:
            if not any(function is entry for entry in self.entries):
                for parameter in function.parameters or []:
                    if id(parameter) not in self.reached:
                        self.take_values(parameter)

    @staticmethod
    def take_values(parameter):
        if _is_constant_table(parameter):
            parameter.qualifiers = [
                value for value in parameter.qualifiers if value != "constant"
            ]
            marks = _layout_marks(parameter)
            parameter.attributes = [
                value for value in parameter.attributes or [] if value not in marks
            ]

    def follow(self, node, names):
        """Note which calls under ``node`` pass on one of the buffers ``names``, whose layouts are its values."""
        names = dict(names)
        for slot in child_slot_list(node):
            child = get_child(node, *slot)
            if isinstance(child, A.VariableNode):
                self.follow(child, names)
                names.pop(child.name, None)
            elif isinstance(child, A.ASTNode):
                self.follow(child, names)
        for function in self.called(node):
            for position, parameter in enumerate(function.parameters):
                argument = getattr(node.arguments[position], "name", None)
                if argument not in names:
                    continue
                self.held.setdefault(id(node), set()).add(position)
                if _is_constant_table(parameter) and id(parameter) not in self.reached:
                    self.reached.add(id(parameter))
                    if not _layout_marks(parameter):
                        parameter.attributes = [
                            *(parameter.attributes or []),
                            *names[argument],
                        ]
                        self.has_layouts |= bool(names[argument])
                    self.follow(
                        function.body, {parameter.name: _layout_marks(parameter)}
                    )

    def called(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return []
        name = getattr(node.function, "name", node.function)
        return [
            function
            for function in self.functions.get(name, [])
            if len(function.parameters or []) == len(node.arguments)
        ]

    def redirect(self, function):
        """Give the calls of ``function`` that pass a table a copy of a function that is given a buffer elsewhere."""
        for node in list(iter_subtree_nodes(function.body)):
            for called in self.called(node)[:1]:
                held = self.held.get(id(node), set())
                tables = tuple(
                    position
                    for position, parameter in enumerate(called.parameters)
                    if _is_constant_table(parameter) and position not in held
                )
                if any(
                    id(called.parameters[position]) in self.reached
                    for position in tables
                ):
                    node.function = A.IdentifierNode(self.copy(called, tables))

    def copy(self, function, tables):
        key = id(function), tables
        if key not in self.copies:
            copied = clone(function)
            copied.name = self.names.fresh(f"{function.name}_values")
            self.copies[key] = copied.name
            buffers = {}
            for position, parameter in enumerate(copied.parameters):
                if position in tables:
                    self.take_values(parameter)
                elif _is_constant_table(parameter):
                    self.reached.add(id(parameter))
                    buffers[parameter.name] = _layout_marks(parameter)
            self.follow(copied.body, buffers)
            for functions in self.scopes():
                for index, other in enumerate(functions):
                    if other is function:
                        functions.insert(index + 1, copied)
                        break
            self.redirect(copied)
        return self.copies[key]

    def scopes(self):
        yield self.program.functions
        for stage in program_stages(self.program):
            yield stage.local_functions


def bind_constant_arrays(program, target) -> None:
    """Declare the constant array arguments of the entry points of ``program`` as buffers."""
    target = str(target or "").lower()
    if not isinstance(program, A.ShaderNode):
        return
    if target in _HLSL:
        receivers = _TableReceivers(program)
        receivers.run()
        if not receivers.has_layouts:
            return
    elif target not in _TARGETS:
        return
    arguments = _Arguments(program)
    for stage in program_stages(program):
        if getattr(stage, "entry_point", None) is not None:
            arguments.entry(stage.entry_point)
