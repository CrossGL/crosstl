"""Structures with gaps, built from a list of values in Metal output.

A Metal structure that a constant buffer holds declares its padding and keeps each element of an array in a register of
16 bytes (:mod:`..codegen.metal_hlsl_buffer_layout`):

.. code-block:: metal

    struct Light { packed_float3 pos; float range; float2 uv; char _pad3[8]; float4 w[3]; };

``Light{pos, range, uv, {1, 2, 3}}`` gives the third value list to the padding, and the array nothing.
:func:`write_placed_constructors` calls a function instead, which stores each value as any other statement does:

.. code-block:: glsl

    Light cgl_Light_of(vec3 value0, float value1, vec2 value2, float value3, float value4, float value5) {
        Light made = {}; made.pos = value0; ... made.w[0] = value3; ... return made;
    }

A constant outside of the functions can't call one, so a function that reads it declares it itself.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.glsl_block_layout import (
    GLSL_BLOCK_LAYOUTS,
    STD140_LAYOUT,
    declared_buffer_layout,
)
from ..codegen.hlsl_buffer_layout import (
    HLSL_CBUFFER_LAYOUT,
    HLSL_STRUCTURED_LAYOUT,
    HlslLayoutError,
)
from ..codegen.metal_hlsl_buffer_layout import MetalHlslBufferLayouts
from ..codegen.push_constant_blocks import is_push_constant, push_constant_block_layout
from .constant_buffers import constant_buffer_element
from .declaration_scopes import FreshNames
from .hub_types import call_name, element_type_node, iter_functions
from .lane_reads import parse_helper_function
from .member_placements import _Structs, _variables
from .metal_shared_records import placed_planner, reached_structures
from .rewrite import clone, is_pure
from .structured_layouts import _rename_hiding_locals
from .union_constructors import _Constructors
from .union_word_views import _int, _type_name, _Unions

__all__ = ["write_placed_constructors"]

_PLACED_LAYOUTS = frozenset(
    {HLSL_CBUFFER_LAYOUT, HLSL_STRUCTURED_LAYOUT, *GLSL_BLOCK_LAYOUTS}
)
# A longer array value becomes one argument.
_MAX_ELEMENTS = 64


def _placed_declarations(program):
    """``(declaration, layout)`` for each buffer of ``program`` whose structures Metal output declares member by
    member."""
    blocks = list(program.cbuffers or [])
    for stage in (program.stages or {}).values():
        blocks.extend(getattr(stage, "local_cbuffers", None) or [])
    for block in blocks:
        if is_push_constant(block):
            yield block, push_constant_block_layout(block, "metal", block.name)
        else:
            yield block, declared_buffer_layout(block.attributes) or STD140_LAYOUT
    for variable in _variables(program):
        declared = getattr(variable, "var_type", None)
        layout = declared_buffer_layout(getattr(variable, "attributes", None))
        if is_push_constant(variable):
            layout = push_constant_block_layout(variable, "metal", variable.name)
        elif layout is None and constant_buffer_element(declared) is not None:
            layout = STD140_LAYOUT
        yield variable, layout
    for function in iter_functions(program):
        for parameter in function.parameters or []:
            yield parameter, declared_buffer_layout(
                getattr(parameter, "attributes", None)
            )


def _has_gaps(planner, structs, name, layout):
    """Whether the members of structure ``name`` in Metal output differ from the values that a program gives them."""
    struct = structs.structs[name]
    try:
        plan = planner.plan_members(
            name, structs.layout_type(name, struct.members, True), layout
        )
    except HlslLayoutError:
        return False  # The generator names what it can't place.
    return planner.has_gaps(plan)


def _structures_with_gaps(program):
    structs = _Structs(program)
    found, seen = set(), set()
    planners = {HLSL_CBUFFER_LAYOUT: placed_planner(program, structs)}
    for declaration, layout in _placed_declarations(program):
        if layout not in _PLACED_LAYOUTS:
            continue
        for name in reached_structures([declaration], structs.structs):
            if (name, layout) not in seen:
                seen.add((name, layout))
                if layout not in planners:
                    planners[layout] = MetalHlslBufferLayouts(None)
                if _has_gaps(planners[layout], structs, name, layout):
                    found.add(name)
    return found


class _PlacedConstructors(_Constructors):
    """Replaces the constructors of structures with gaps in the functions of a program."""

    def __init__(self, program, names):
        super().__init__(program, _Unions(program, plans=False), "metal", names)
        self.taken = {node.name for node in program.structs or []}
        self.taken.update(function.name for function in iter_functions(program))
        self.functions = {}  # (structure, places) -> the function that makes one

    def _made(self, node):
        named = getattr(node, "named_arguments", None)
        if named and isinstance(node, (A.FunctionCallNode, A.ConstructorNode)):
            is_call = isinstance(node, A.FunctionCallNode)
            name = call_name(node) if is_call else _type_name(node.constructor_type)
            if name in self.makers and not node.arguments:
                return self._function_call(name, list(named.items()), node)
            return None
        return super()._made(node)

    def _call(self, name, values, place):
        members = [member.name for member in self.unions.structs[name].members]
        if not values or len(values) > len(members):
            return None
        if len(values) == 1 and not isinstance(place, A.ArrayLiteralNode):
            struct = self.unions.struct_named(self._type_of(values[0]))
            if len(members) > 1 or (struct is not None and struct.name == name):
                return None  # A copy.
        return self._function_call(name, list(zip(members, values)), place)

    def _function_call(self, name, values, place):
        """The call that makes structure ``name`` from ``(member, value)`` pairs, or ``None``."""
        types = self._member_types(name)
        leaves = []
        if any(
            member not in types
            or not self._leaves(types[member], value, f"made.{member}", leaves)
            for member, value in values
        ):
            return None
        key = (name, tuple(path for path, _type_node, _value in leaves))
        if key not in self.functions:
            self.functions[key] = self._function(name, leaves)
        made = A.FunctionCallNode(
            A.IdentifierNode(self.functions[key].name),
            [value for _path, _type_node, value in leaves],
        )
        made.source_location = getattr(place, "source_location", None)
        self.changed += 1
        return made

    def _member_types(self, name):
        return {
            member.name: member.member_type
            for member in self.unions.structs[name].members
        }

    def _leaves(self, type_node, value, path, leaves):
        """Add ``(place, type, value)`` for each value that ``value`` gives to ``path``; ``False`` for a list that is
        none of its type."""
        element = element_type_node(type_node)
        if not isinstance(value, A.ArrayLiteralNode):
            extent = _int(type_node.size) if element is not None else None
            if extent is None or extent > _MAX_ELEMENTS or not is_pure(value):
                leaves.append((path, type_node, value))
                return True
            return all(
                self._leaves(
                    element,
                    A.ArrayAccessNode(clone(value), _number(index)),
                    f"{path}[{index}]",
                    leaves,
                )
                for index in range(extent)
            )
        if element is not None:
            return all(
                self._leaves(element, item, f"{path}[{index}]", leaves)
                for index, item in enumerate(value.elements)
            )
        struct = self.unions.struct_named(type_node)
        if struct is not None:
            return len(value.elements) <= len(struct.members) and all(
                self._leaves(member.member_type, item, f"{path}.{member.name}", leaves)
                for member, item in zip(struct.members, value.elements)
            )
        if len(value.elements) == 1:
            return self._leaves(type_node, value.elements[0], path, leaves)
        return not value.elements

    def _function(self, name, leaves):
        base = function_name = f"cgl_{name}_of"
        number = 1
        while function_name in self.taken:
            number += 1
            function_name = f"{base}{number}"
        self.taken.add(function_name)
        parameters = ", ".join(f"float value{i}" for i in range(len(leaves)))
        writes = " ".join(f"{leaf[0]} = value{i};" for i, leaf in enumerate(leaves))
        function = parse_helper_function(
            f"{name} {function_name}({parameters}) {{ {name} made = {{}}; {writes} return made; }}"
        )
        for parameter, (_path, type_node, _value) in zip(function.parameters, leaves):
            parameter.param_type = clone(type_node)
        return function


def _number(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _declare_constants_in_functions(program, names):
    """Declare the constants of ``program`` that hold one of the structures ``names`` in the functions that read them.

    ``constant Light sun = ...`` takes no call as its value.
    """
    structs = _Structs(program).structs
    held = {
        constant.name: A.VariableNode(
            constant.name, constant.const_type, constant.value, qualifiers=["const"]
        )
        for constant in program.constants or []
    }
    for variable in program.global_variables or []:
        if (
            isinstance(variable, A.VariableNode)
            and variable.initial_value is not None
            and "const" in {str(name) for name in variable.qualifiers or []}
        ):
            held[variable.name] = variable
    held = {
        name: variable
        for name, variable in held.items()
        if names & reached_structures([variable.var_type], structs)
    }
    if not held:
        return
    fresh = FreshNames(program)
    for function in list(iter_functions(program)):
        if getattr(function, "body", None) is None:
            continue
        used, pending = set(), [function.body]
        while pending:
            read = {
                node.name
                for node in pending.pop().walk()
                if isinstance(node, A.IdentifierNode) and node.name in held
            }
            pending.extend(held[name].initial_value for name in read - used)
            used |= read
        used -= {parameter.name for parameter in function.parameters or []}
        if not used:
            continue
        _rename_hiding_locals(program, function, used, fresh)
        declared = []
        for name, variable in held.items():
            if name in used:
                local = clone(variable)
                local.qualifiers = [
                    word for word in local.qualifiers if str(word) != "static"
                ]
                declared.append(local)
        function.body.statements[0:0] = declared
    program.global_variables = [
        variable
        for variable in program.global_variables
        if held.get(getattr(variable, "name", None)) is not variable
    ]
    program.constants = [
        constant for constant in program.constants or [] if constant.name not in held
    ]


def write_placed_constructors(program, target) -> int:
    """Call a function where ``program`` makes a structure with gaps from values; returns how many such places there
    are."""
    if target != "metal" or not isinstance(program, A.ShaderNode):
        return 0
    names = _structures_with_gaps(program)
    if not names:
        return 0
    _declare_constants_in_functions(program, names)
    rewriter = _PlacedConstructors(program, names)
    rewriter.run_program()
    program.functions[0:0] = list(rewriter.functions.values())
    return rewriter.changed
