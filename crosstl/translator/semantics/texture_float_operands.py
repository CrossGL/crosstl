"""Integer operands of texture sampling calls, converted to the floating point that every sampling function takes.

HLSL, MSL, GLSL and Slang convert an integer level, bias, comparison reference, gradient or coordinate where the
sampling function expects ``float``: ``t.SampleLevel(s, uv, 0)``, ``d.SampleCmp(c, uv, 1)``, ``t.Sample(s, id.xy)``.
HLSL also repeats a scalar over a coordinate or gradient vector: ``t.SampleLevel(s, 0.5, 1)``. CrossGL keeps the
operands as written. GLSL ES, WGSL, SPIR-V, Rust and Mojo convert nothing, and the generators refuse integer
references, gradients and coordinates. :func:`convert_texture_operands` writes the conversion out:
``textureLod(t, s, uv, float(level))``, ``texture(t, s, vec2(id.xy))``. An operand whose type cannot be inferred stays
as it is, and so does an integer level or bias for targets whose own functions convert it.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..codegen.image_access_contracts import (
    TEXTURE_COMPARE_INTRINSIC_NAMES,
    TEXTURE_GATHER_COMPARE_INTRINSIC_NAMES,
    TEXTURE_IMPLICIT_SAMPLER_INTRINSIC_NAMES,
)
from .hub_types import call_name, element_type_node
from .memory_places import literal_int
from .rewrite import call, child_slot_list, get_child
from .scoped_walk import ScopedWalker

__all__ = ["convert_texture_operands", "coordinate_position", "resource_type_name"]

_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl", "directx", "hlsl"})
# Targets whose sampling functions convert an integer level or bias themselves.
_LEVEL_CONVERTING_TARGETS = frozenset({"metal", "slang"})
_OPERATIONS = (
    TEXTURE_IMPLICIT_SAMPLER_INTRINSIC_NAMES
    | TEXTURE_COMPARE_INTRINSIC_NAMES
    | TEXTURE_GATHER_COMPARE_INTRINSIC_NAMES
)
_IMAGE = re.compile(r"(1D|2D|3D|Cube)(MS)?(Array)?", re.IGNORECASE)
_IMAGE_LANES = {"1d": 1, "2d": 2, "3d": 3, "cube": 3}
_SAMPLERS = frozenset(
    {
        "sampler",
        "samplerShadow",
        "comparison_sampler",
        "SamplerState",
        "SamplerComparisonState",
    }
)


def resource_type_name(type_node):
    """The name of a texture, image or sampler type, or of the element of an array of them."""
    element = element_type_node(type_node) if type_node is not None else None
    node = element if element is not None else type_node
    return node if isinstance(node, str) else getattr(node, "name", None)


def coordinate_position(scope, arguments):
    """The coordinate's position in a sampling call: after the texture, and after the sampler of a call that names one."""
    if len(arguments) < 2:
        return None
    if scope.infer(arguments[1]) is not None:
        return 1
    sampler = arguments[1]
    if resource_type_name(scope.node_type(sampler)) in _SAMPLERS or (
        isinstance(sampler, A.FunctionCallNode) and call_name(sampler) == "sampler"
    ):
        return 2
    return None


def _base_level_reads(body):
    """Single reads of top-level float locals initialized to zero.

    A reference before declaration, another declaration, a write, taking the address
    or passing the variable anywhere else all disqualify the name. Count occurrences
    even when two expressions share an identifier node.
    """
    levels = {}
    excluded = set()

    def visit(node):
        if isinstance(node, A.IdentifierNode):
            if node.name in levels and levels[node.name] is None:
                levels[node.name] = node
            else:
                excluded.add(node.name)
            return
        if isinstance(node, A.VariableNode):
            excluded.add(node.name)
        for field, key in child_slot_list(node):
            visit(get_child(node, field, key))

    for statement in getattr(body, "statements", None) or []:
        if (
            isinstance(statement, A.VariableNode)
            and statement.name not in levels
            and isinstance(statement.var_type, A.PrimitiveType)
            and statement.var_type.name == "float"
            and not statement.attributes
            and not statement.qualifiers
            and not statement.resource_qualifiers
            and isinstance(statement.initial_value, A.LiteralNode)
            and type(statement.initial_value.value) in (int, float)
            and statement.initial_value.value == 0
        ):
            levels[statement.name] = None
        else:
            visit(statement)
    return {name: use for name, use in levels.items() if name not in excluded}


class _Conversions(ScopedWalker):
    def __init__(self, program, target):
        super().__init__(program)
        self.converts_levels = target not in _LEVEL_CONVERTING_TARGETS
        self.metal = target == "metal"

    def run(self, function, stage):
        self.body = function.body
        self.base_levels = None
        super().run(function, stage)

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name, arguments = call_name(node), node.arguments or []
        if name not in _OPERATIONS or name in self.scope.functions:
            return
        image = _IMAGE.search(
            str(resource_type_name(self.scope.node_type(arguments[0])))
        )
        position = coordinate_position(self.scope, arguments)
        if image is None or position is None or position >= len(arguments):
            return
        shape, _multisample, array = image.groups()
        gradient = _IMAGE_LANES[shape.lower()]
        coordinate = gradient + bool(array) + ("Proj" in name)
        self._convert(arguments, position, coordinate)
        position += 1
        if "Compare" in name:
            self._convert(arguments, position, 1)
            position += 1
        if "Gather" in name:
            # A component and offsets, which stay integers.
            return
        if "Grad" in name:
            self._convert(arguments, position, gradient)
            self._convert(arguments, position + 1, gradient)
            position += 2
        elif "Lod" in name:
            if (
                self.metal
                and name == "textureLod"
                and gradient == 1
                and len(arguments) == position + 1
                and isinstance(arguments[position], A.IdentifierNode)
            ):
                # Only Metal kernel sampling can use the base level here.
                # Its generator checks the stages before accepting a literal zero.
                if self.base_levels is None:
                    self.base_levels = _base_level_reads(self.body)
                level = arguments[position]
                if self.base_levels.get(level.name) is level:
                    arguments[position] = A.LiteralNode(0.0, A.PrimitiveType("float"))
            self._convert_level(arguments, position)
            position += 1
        position += "Offset" in name
        for index in range(position, len(arguments)):
            # A level clamp, a bias.
            self._convert_level(arguments, index)

    def _convert_level(self, arguments, index):
        if self.converts_levels:
            self._convert(arguments, index, 1)

    def _convert(self, arguments, index, lanes):
        if index >= len(arguments):
            return
        value = self.scope.infer(arguments[index])
        if value is None or value.kind not in "iuf":
            return
        operand = arguments[index]
        if value.lanes == 1 and value.kind != "f":
            literal = literal_int(operand)
            operand = (
                A.LiteralNode(float(literal), A.PrimitiveType("float"))
                if literal is not None
                else call("float", [operand])
            )
        if value.lanes == 1 and lanes > 1:
            operand = call(f"vec{lanes}", [operand])
        elif value.lanes > 1 and value.kind != "f":
            operand = call(f"vec{value.lanes}", [operand])
        # ``arguments`` and its ``args`` alias share one list.
        arguments[index] = operand


def convert_texture_operands(program, target) -> None:
    """Convert the integer operands of ``program``'s texture sampling calls for ``target``."""
    target = str(target or "").lower()
    if target not in _KEEPING_TARGETS and isinstance(program, A.ShaderNode):
        _Conversions(program, target).run_program()
