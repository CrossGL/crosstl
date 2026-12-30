"""Structures with all their members zero, written ``S()`` where they are a value.

HLSL writes one as ``(S)0``, C++ as ``S()`` and ``S{}``, and ``{}`` where the type is known. The readers spell every
member out, ``S(0.0, In[2](In(float[3](0.0), ivec2(0)), ...))``, or keep ``S()`` and ``{}``. Several targets have no
array value inside an expression, none for a structure without members, or no constructor without arguments.

:func:`shorten_zero_structures` leaves one form for the generators, ``S()``, and each writes what its language has:
``(S)0`` in HLSL, ``OpConstantNull`` in SPIR-V, the full constructor in GLSL. It rewrites

- a constructor whose arguments are all zero, where the structure holds an array;
- ``{}`` as an argument for a structure parameter, and as the value that a function returns.

A constructor of scalars, vectors and matrices is a value in every target and stays as it is.

The structures that an entry point takes or returns are the exception. GLSL and Metal output replace them by stage
variables, or by members without arrays, and take a constructor apart for that. ``S()`` is written out for these.

SPIR-V allows a structure without members, but Mesa's compiler fails on a function that takes one, so SPIR-V output
gives it a member. GLSL and WGSL allow no constant buffer without members, which HLSL does.
"""

from __future__ import annotations

import re

from .. import ast as A
from .hub_types import call_name, iter_structs, type_from_name
from .memory_places import literal_int
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker, parameter_type, program_stages
from .static_locals import zero_value

__all__ = ["shorten_zero_structures"]

# CrossGL output keeps the program as written.
_CARRYING = frozenset({"cgl", "crossgl", ""})
_REPLACING_INTERFACES = frozenset({"metal", "opengl", "glsl", "webgl", "gles", "essl"})
_FILLED_BLOCKS = frozenset(
    {"opengl", "glsl", "webgl", "gles", "opengles", "essl", "wgsl", "webgpu"}
)
_MATRIX = re.compile(
    r"(?:[df]|f16)?mat[234](?:x[234])?|(?:float|half|double)[234]x[234]"
)


def shorten_zero_structures(program, target) -> int:
    """Write the zero values of structures as ``S()``; returns how many it rewrote."""
    if str(target or "").lower() in _CARRYING or not isinstance(program, A.ShaderNode):
        return 0
    if str(target).lower() == "vulkan":
        _fill_empty_structures(iter_structs(program))
    elif str(target).lower() in _FILLED_BLOCKS:
        _fill_empty_structures(_constant_buffers(program))
    walker = _ZeroStructures(program, str(target).lower())
    if walker.scope.structs:
        walker.run_program()
    return walker.rewrites


class _ZeroStructures(ScopedWalker):
    def __init__(self, program, target):
        super().__init__(program)
        # Whether ``{}`` becomes ``S()`` where it is the value of a variable too.
        self.lists = target == "mojo"
        self.rewrites = 0
        self.returned = None
        self.enumerations = {
            node.name for node in iter_structs(program) if isinstance(node, A.EnumNode)
        }
        self.interfaces = {
            self._structure(declared)
            for stage in program_stages(program)
            for declared in _interface_types(stage.entry_point)
            if target in _REPLACING_INTERFACES
        }
        self.parameters = {}
        for function in _functions(program):
            types = [parameter_type(p) for p in function.parameters or []]
            key = function.name, len(types)
            if key in self.parameters:
                # The call alone does not say which overload's structure an empty list stands for.
                types = [None] * len(types)
            self.parameters[key] = types

    def run(self, function, stage):
        self.returned = self._structure(function.return_type)
        super().run(function, stage)

    def visit_declaration(self, node):
        name = self._structure(node.var_type)
        if self.lists and name is not None and _is_empty_list(node.initial_value):
            set_child(node, "initial_value", None, self._zero(name))
        self._shorten_values(node)

    def visit(self, node):
        if isinstance(node, A.ReturnNode):
            if self.returned is not None and _is_empty_list(node.value):
                set_child(node, "value", None, self._zero(self.returned))
        elif isinstance(node, A.FunctionCallNode):
            arguments = node.arguments or []
            types = self.parameters.get((call_name(node), len(arguments)), ())
            for index, declared in enumerate(types):
                name = self._structure(declared)
                if name is not None and _is_empty_list(arguments[index]):
                    set_child(node, "arguments", index, self._zero(name))
        elif self.lists and isinstance(node, A.AssignmentNode):
            name = self._structure(self.scope.node_type(node.target))
            if node.operator == "=" and name is not None and _is_empty_list(node.value):
                set_child(node, "value", None, self._zero(name))
        self._shorten_values(node)

    def _shorten_values(self, node):
        for field, key in child_slot_list(node):
            value = get_child(node, field, key)
            name = self._zero_structure(value)
            if name is not None and name not in self.interfaces:
                set_child(node, field, key, self._zero(name))
            elif (
                isinstance(value, A.FunctionCallNode)
                and not value.arguments
                and call_name(value) in self.interfaces - set(self.scope.functions)
            ):
                set_child(node, field, key, self._zero(call_name(value)))

    def _zero(self, name):
        self.rewrites += 1
        members = self._zero_members(name) if name in self.interfaces else None
        return A.FunctionCallNode(A.IdentifierNode(name), members or [])

    def _zero_members(self, name):
        """A zero for each member of the structure ``name``, or ``None`` when one has a type without a constructor."""
        values = [
            self._zero_of(declared) for declared in self.scope.structs[name].values()
        ]
        return None if None in values else values

    def _zero_of(self, declared):
        if isinstance(declared, A.ArrayType):
            count = literal_int(declared.size)
            zeros = [
                zero_value(declared.element_type) for _element in range(count or 0)
            ]
            if not zeros or zeros[0] is None:
                return None
            # A vector's zero is a call of its constructor.
            element = call_name(zeros[0]) or declared.element_type.name
            return A.FunctionCallNode(A.IdentifierNode(f"{element}[{count}]"), zeros)
        name = self._structure(declared)
        if name is None:
            return zero_value(declared)
        members = self._zero_members(name)
        return members and A.FunctionCallNode(A.IdentifierNode(name), members)

    # Types --------------------------------------------------------------------------------------------------------
    def _structure(self, declared):
        """The name of the structure that the type ``declared`` is, or ``None``."""
        name = getattr(declared, "name", None)
        if name in self.enumerations or getattr(declared, "generic_args", None):
            return None
        return name if name in self.scope.structs else None

    def _holds_array(self, name, inside=()):
        for declared in self.scope.structs[name].values():
            if isinstance(declared, A.ArrayType) or "[" in str(
                getattr(declared, "name", "")
            ):
                return True
            inner = self._structure(declared)
            if inner is not None and inner not in inside:
                if self._holds_array(inner, (*inside, name)):
                    return True
        return False

    # Values -------------------------------------------------------------------------------------------------------
    def _zero_structure(self, value):
        """The structure whose zero ``value`` spells in a longer form than ``S()``, or ``None``."""
        if isinstance(value, A.ConstructorNode):
            name = self._structure(value.constructor_type)
        elif isinstance(value, A.FunctionCallNode):
            name = call_name(value)
            if name not in self.scope.structs or name in self.scope.functions:
                return None
            if not value.arguments:
                return None
        else:
            return None
        if name is None or not self._is_zero(value):
            return None
        given = (value.arguments or []) or getattr(value, "named_arguments", None)
        return name if not given or self._holds_array(name) else None

    def _is_zero(self, value):
        if isinstance(value, A.LiteralNode):
            return not isinstance(value.value, str) and value.value == 0
        if isinstance(value, A.ArrayLiteralNode):
            return all(map(self._is_zero, value.elements or []))
        if isinstance(value, A.ConstructorNode):
            named = (getattr(value, "named_arguments", None) or {}).values()
            return all(map(self._is_zero, [*(value.arguments or []), *named]))
        if isinstance(value, A.FunctionCallNode) and self._constructs(call_name(value)):
            return all(map(self._is_zero, value.arguments or []))
        return False

    def _constructs(self, name):
        """Whether ``name`` is a type, so that calling it makes a value of its arguments alone."""
        name = str(name or "").split("[")[0]
        return name not in self.scope.functions and (
            name in self.scope.structs
            or type_from_name(name) is not None
            or _MATRIX.fullmatch(name) is not None
        )


def _constant_buffers(program):
    yield from getattr(program, "cbuffers", None) or []
    for stage in program_stages(program):
        yield from getattr(stage, "local_cbuffers", None) or []


def _fill_empty_structures(structures):
    for structure in structures:
        if isinstance(structure, A.StructNode) and not structure.members:
            structure.members = [
                A.StructMemberNode("cgl_unused", A.PrimitiveType("int"))
            ]


def _interface_types(entry_point):
    if entry_point is None:
        return []
    return [
        entry_point.return_type,
        *(parameter_type(parameter) for parameter in entry_point.parameters or []),
    ]


def _is_empty_list(value):
    return isinstance(value, A.ArrayLiteralNode) and not value.elements


def _functions(program):
    for functions in [
        getattr(program, "functions", None),
        *(getattr(s, "local_functions", None) for s in program_stages(program)),
    ]:
        for function in functions or []:
            if isinstance(function, A.FunctionNode):
                yield function
