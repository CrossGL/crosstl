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

HLSL output declares the argument of a kernel as a structured buffer itself, and declared the parameters of functions so
too. A call that passes a constant table of the program, ``mix(table)``, then had no function to go to. Such a parameter
becomes a pointer as well, for which HLSL output writes one function for each memory that the calls pass, or an array by
value where the function uses the array as a whole.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.glsl_block_layout import declared_buffer_layout
from ..codegen.hlsl_buffer_layout import BUFFER_LAYOUT_ATTRIBUTE
from .constant_table_arguments import constant_array_parameters
from .hub_types import call_name, iter_functions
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

# HLSL output declares such an argument as a structured buffer itself, and CUDA, HIP and Metal take the address.
_TARGETS = frozenset(
    {"slang", "spirv", "vulkan", "opengl", "webgl", "wgsl", "rust", "mojo", "opencl"}
)
_HLSL_TARGETS = frozenset({"directx", "hlsl"})


def _is_constant_array(parameter):
    held = parameter.param_type
    return (
        isinstance(held, A.ArrayType)
        and not isinstance(held.element_type, A.ArrayType)
        and "constant" in (parameter.qualifiers or [])
    )


def _is_constant_buffer(parameter):
    """Whether the reader has declared a constant array or pointer as a buffer already."""
    return getattr(parameter.param_type, "name", None) == "StructuredBuffer" and any(
        str(attribute.name).lower() == "constant"
        for attribute in parameter.attributes or []
    )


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


def _is_only_indexed(node, name, pointed, functions):
    """Whether each use of the array ``name`` below ``node`` reads an element or passes it to a parameter in ``pointed``."""
    for field, position in child_slot_list(node):
        child = get_child(node, field, position)
        if isinstance(child, A.IdentifierNode) and child.name == name:
            if isinstance(node, A.ArrayAccessNode) and field in ("array_expr", "array"):
                continue
            called = getattr(getattr(node, "function", None), "name", None)
            taken = functions.get(called)
            if (
                field != "arguments"
                or taken is None
                or position >= len(taken.parameters or [])
                or (called, taken.parameters[position].name) not in pointed
            ):
                return False
        elif isinstance(child, A.ASTNode) and not _is_only_indexed(
            child, name, pointed, functions
        ):
            return False
    return True


def _mark_layouts(program, functions, pointed) -> None:
    """Give the parameters in ``pointed`` the layout that the buffers passed to them declare."""
    changed = True
    while changed:
        changed = False
        for function in iter_functions(program):
            marks = {
                parameter.name: attribute
                for parameter in function.parameters or []
                for attribute in parameter.attributes or []
                if str(attribute.name).lower() == BUFFER_LAYOUT_ATTRIBUTE
            }
            if not marks or function.body is None:
                continue
            for node in iter_subtree_nodes(function.body):
                called = call_name(node) if isinstance(node, A.FunctionCallNode) else ""
                taken = getattr(functions.get(called), "parameters", None) or []
                for parameter, argument in zip(taken, node.arguments if taken else ()):
                    mark = marks.get(getattr(argument, "name", None))
                    if (
                        mark is not None
                        and (called, parameter.name) in pointed
                        and declared_buffer_layout(parameter.attributes) is None
                    ):
                        parameter.attributes = [*(parameter.attributes or []), mark]
                        changed = True


def _pass_tables(program) -> None:
    """Let the functions that a call gives a constant table of ``program`` take one in HLSL."""
    tables = constant_array_parameters(program)
    if not tables:
        return
    entries = {id(stage.entry_point) for stage in program_stages(program)}
    functions = {
        function.name: function
        for function in iter_functions(program)
        if id(function) not in entries
    }
    parameters = {
        (function.name, parameter.name): parameter
        for function in functions.values()
        for parameter in function.parameters or []
        if (function.name, parameter.name) in tables and _is_constant_array(parameter)
    }
    pointed = set(parameters)
    while True:
        copied = {
            (function, name)
            for function, name in pointed
            if not _is_only_indexed(functions[function].body, name, pointed, functions)
        }
        if not copied:
            break
        pointed -= copied
    for key, parameter in parameters.items():
        if key in pointed:
            _Arguments._point(parameter)
        else:
            parameter.qualifiers = [
                value for value in parameter.qualifiers if value != "constant"
            ]
    if pointed:
        _bind_entries(program)
        _mark_layouts(program, functions, pointed)


def _bind_entries(program):
    arguments = _Arguments(program)
    for stage in program_stages(program):
        if getattr(stage, "entry_point", None) is not None:
            arguments.entry(stage.entry_point)


def bind_constant_arrays(program, target) -> None:
    """Declare the constant array arguments of the entry points of ``program`` as buffers."""
    if str(target or "").lower() in _HLSL_TARGETS and isinstance(program, A.ShaderNode):
        _pass_tables(program)
        return
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    _bind_entries(program)
