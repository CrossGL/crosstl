"""OpenGL's subgroup reads of another lane's 64-bit integer, written with its two 32-bit words.

``GL_KHR_shader_subgroup`` declares ``subgroupShuffle`` and the functions like it for 32-bit integers. The overloads
for 64-bit ones need ``GL_EXT_shader_subgroup_extended_types_int64``, an extension for Vulkan. What another lane holds
is its bits, so both words move with one call of the 32-bit function::

    int64_t crossgl_WaveReadLaneAt_int64_t(int64_t value, uint lane) {
        uvec2 words = WaveReadLaneAt(uvec2(uint(value), uint(uint64_t(value) >> 32u)), lane);
        return int64_t((uint64_t(words.y) << 32u) | uint64_t(words.x));
    }

A vector moves one component at a time. Sums and comparisons need the whole number, so they are not among these.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import HubType
from .lane_reads import (
    COMPONENTS,
    parse_helper_function,
    type_spelling,
    wave_operand_type,
)
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["move_wide_lanes_as_words"]

_TARGETS = frozenset({"opengl"})
_UINT = HubType("u", 32)
# Operation -> the number of values it moves; its other operands are lane numbers.
_MOVES = {
    **dict.fromkeys(
        "WaveReadLaneAt WaveReadLaneFirst WaveShuffleDown WaveShuffleUp WaveShuffleXor "
        "QuadReadLaneAt QuadReadAcrossX QuadReadAcrossY QuadReadAcrossDiagonal".split(),
        1,
    ),
    "WaveShuffleAndFillUp": 2,
}


def _helper_source(name, operation, value: HubType, counts):
    spelling, scalar = type_spelling(value), type_spelling(value.scalar)
    values = ["value", "filling"][: _MOVES[operation]]
    lanes = [f"lane{place}" for place in range(counts)]
    parameters = [f"{spelling} {each}" for each in values]
    parameters += [f"uint {each}" for each in lanes]
    lines, results = [], []
    for component in COMPONENTS[: value.lanes]:
        part = f".{component}" if value.lanes > 1 else ""
        words = [
            f"uvec2(uint({each}{part}), uint(uint64_t({each}{part}) >> 32u))"
            for each in values
        ]
        lines.append(
            f"    uvec2 {component} = {operation}({', '.join([*words, *lanes])});\n"
        )
        results.append(
            f"{scalar}((uint64_t({component}.y) << 32u) | uint64_t({component}.x))"
        )
    result = ", ".join(results)
    if value.lanes > 1:
        result = f"{spelling}({result})"
    return (
        f"{spelling} {name}({', '.join(parameters)}) {{\n"
        f"{''.join(lines)}"
        f"    return {result};\n"
        "}\n"
    )


class _WideLaneMoves(ScopedWalker):
    infers_locals = True

    def __init__(self, program):
        super().__init__(program)
        self.functions = {}
        self.taken = {
            getattr(node, "name", None)
            for node in program.walk()
            if isinstance(node, (A.FunctionNode, A.VariableNode, A.IdentifierNode))
        }

    def _walk(self, node):
        super()._walk(node)
        if isinstance(node, A.VariableNode):
            self.visit(node)

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.WaveOpNode) and child.operation in _MOVES:
                written = self._written(child)
                if written is not None:
                    written.source_location = child.source_location
                    set_child(node, field, key, written)

    def _written(self, node):
        arguments = list(node.arguments or [])
        moved = _MOVES[node.operation]
        value = wave_operand_type(self.scope, arguments[0]) if arguments else None
        if value is None or value.kind not in "iu" or value.bits != 64:
            return None
        if any(
            wave_operand_type(self.scope, argument) != value
            for argument in arguments[1:moved]
        ):
            return None
        for index in range(moved, len(arguments)):
            if wave_operand_type(self.scope, arguments[index]) != _UINT:
                arguments[index] = call("uint", [arguments[index]])
        written = call(
            self._helper(node.operation, value, len(arguments) - moved), arguments
        )
        written.annotations["cgl_rule_type"] = value
        return written

    def _helper(self, operation, value, counts):
        key = (operation, value, counts)
        if key not in self.functions:
            stem = name = f"crossgl_{operation}_{type_spelling(value)}"
            suffix = 1
            while name in self.taken:
                suffix += 1
                name = f"{stem}_{suffix}"
            self.taken.add(name)
            self.functions[key] = parse_helper_function(
                _helper_source(name, operation, value, counts)
            )
        return self.functions[key].name


def move_wide_lanes_as_words(program, target) -> int:
    """Write the reads of other lanes' 64-bit integers in ``program`` as helper calls; returns how many it added."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    if not any(
        isinstance(node, A.WaveOpNode) and node.operation in _MOVES
        for node in program.walk()
    ):
        return 0
    lowering = _WideLaneMoves(program)
    lowering.run_program()
    program.functions = [
        *lowering.functions.values(),
        *(getattr(program, "functions", None) or []),
    ]
    return len(lowering.functions)
