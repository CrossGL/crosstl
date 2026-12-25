"""Metal's quad-group and shuffle-and-fill functions, computed from reads of single lanes.

CrossGL has no operation for ``quad_prefix_*``, ``quad_broadcast_first``, ``quad_is_first``, ``quad_shuffle_and_fill_*``
and ``simd_shuffle_and_fill_down``, so the Metal importer keeps their names. Metal output writes them back.
:func:`lower_metal_lane_functions` gives every other target a CrossGL helper function for each, with the meaning of
MSL 4.1, sections 6.10.2 and 6.10.3:

- A quad-group is four consecutive lanes of a SIMD-group. The prefix functions combine the active lanes below the
  calling one, the inclusive ones with the calling lane, and the first lane is the lowest active one. The ballot tells
  which lanes are active.
- ``shuffle_and_fill`` shifts the values by ``delta`` lanes and fills the lanes that become free from the other
  argument: ``down`` gives lane ``i`` element ``i + delta`` of the values followed by the filling values, ``up``
  element ``i + size - delta`` of the filling values followed by the values. ``size`` is the ``modulo`` argument, by
  default the whole group, and each window of ``size`` lanes shifts on its own.

The generators of WGSL, CUDA, HIP, OpenCL C, Rust and Mojo have no ``WaveShuffleAndFillUp`` either, CrossGL's name of
``simd_shuffle_and_fill_up``, and the SPIR-V generator takes no ``modulo`` with it. ``QuadActiveSum`` is the sum over a
cluster of four lanes where a generator has only that. An operand type that no helper can spell leaves the call as it
is, and the generator refuses it.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import HubType, call_name
from .lane_reads import (
    lane_read,
    parse_helper_function,
    type_spelling,
    wave_operand_type,
)
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["RETURNS_FIRST_ARGUMENT_TYPE", "lower_metal_lane_functions"]

_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl", "metal"})
_FILLS_UP_ITSELF = "WaveShuffleAndFillUp"
_MISSING_OPERATIONS = frozenset({_FILLS_UP_ITSELF, "QuadActiveSum"})
_WITHOUT_FILL = frozenset({"wgsl", "cuda", "hip", "opencl", "rust", "mojo"})
_WITHOUT_QUAD_SUM = frozenset({"slang", "rust"})
_UINT = HubType("u", 32)
_PREFIXES = {
    f"quad_prefix_{scope}_{name}": (scope == "inclusive", operator, neutral)
    for scope in ("inclusive", "exclusive")
    for name, operator, neutral in (("sum", "+", 0), ("product", "*", 1))
}
# Function -> whether it shifts up.
_FILLS_UP = {
    "quad_shuffle_and_fill_up": True,
    "quad_shuffle_and_fill_down": False,
    "simd_shuffle_and_fill_down": False,
    _FILLS_UP_ITSELF: True,
}
_FIRST = frozenset({"quad_broadcast_first", "quad_is_first"})
_NAMES = frozenset(_PREFIXES) | frozenset(_FILLS_UP) | _FIRST
# The functions whose result has the type of their first argument; ``quad_is_first`` alone returns a bool.
RETURNS_FIRST_ARGUMENT_TYPE = _NAMES - {"quad_is_first"}
_PLACE = """    uint place = WaveGetLaneIndex() & 3u;
"""
_QUAD = """    uint quad = WaveGetLaneIndex() - place;
"""
_ACTIVE = """    uvec4 ballot = WaveActiveBallot(true);
    uint active = (ballot[(WaveGetLaneIndex() >> 5u) & 3u] >> (WaveGetLaneIndex() & 28u)) & 15u;
"""


def _quad_read(value, spelling, lane):
    return lane_read(value, spelling, "value", f"quad + {lane}")


def _prefix_source(name, metal, value, spelling):
    inclusive, operator, neutral = _PREFIXES[metal]
    order = "<=" if inclusive else "<"
    reads = "".join(
        f"    {spelling} value{lane} = {_quad_read(value, spelling, f'{lane}u')};\n"
        for lane in range(3)
    )
    steps = "".join(
        f"    if ({lane}u {order} place && (active & {1 << lane}u) != 0u) {{\n"
        f"        result = result {operator} value{lane};\n    }}\n"
        for lane in range(3)
    )
    # The last lane of the quad adds nothing to another lane's result.
    if inclusive:
        steps += f"    if (place == 3u) {{\n        result = result {operator} value;\n    }}\n"
    return (
        f"{spelling} {name}({spelling} value) {{\n{_PLACE}{_QUAD}{_ACTIVE}{reads}"
        f"    {spelling} result = {spelling}({neutral});\n{steps}    return result;\n}}\n"
    )


def _first_source(name, _metal, value, spelling):
    first = "((active & 1u) != 0u ? 0u : ((active & 2u) != 0u ? 1u : ((active & 4u) != 0u ? 2u : 3u)))"
    return (
        f"{spelling} {name}({spelling} value) {{\n{_PLACE}{_QUAD}{_ACTIVE}"
        f"    uint first = {first};\n    return {_quad_read(value, spelling, 'first')};\n}}\n"
    )


def _is_first_source(name):
    return (
        f"bool {name}() {{\n{_PLACE}{_ACTIVE}"
        "    return (active & ((1u << place) - 1u)) == 0u;\n}\n"
    )


def _fill_source(name, metal, value, spelling):
    up = _FILLS_UP[metal]
    shifted = "place + size - delta" if up else "place + delta"
    taken = "place >= delta" if up else "place + delta < size"
    return (
        f"{spelling} {name}({spelling} value, {spelling} fill, uint delta, uint size) {{\n"
        "    uint place = WaveGetLaneIndex() % size;\n"
        f"    uint lane = WaveGetLaneIndex() - place + ({shifted}) % size;\n"
        f"    {spelling} moved = {lane_read(value, spelling)};\n"
        f"    {spelling} filled = {lane_read(value, spelling, 'fill')};\n"
        f"    if ({taken}) {{\n        return moved;\n    }}\n    return filled;\n}}\n"
    )


class _LaneFunctions(ScopedWalker):
    infers_locals = True

    def __init__(self, program, target):
        super().__init__(program)
        self.target = target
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
            written = None
            if isinstance(child, A.WaveOpNode):
                if child.operation == _FILLS_UP_ITSELF and (
                    self.target in _WITHOUT_FILL
                    or (self.target == "vulkan" and len(child.arguments) == 4)
                ):
                    written = self._written(child.operation, child)
                elif (
                    self.target in _WITHOUT_QUAD_SUM
                    and child.operation == "QuadActiveSum"
                ):
                    lanes = A.LiteralNode(4, A.PrimitiveType("uint"))
                    written = A.WaveOpNode(
                        "WaveClusteredSum", [*child.arguments, lanes]
                    )
            elif isinstance(child, A.FunctionCallNode):
                name = call_name(child)
                if name in _NAMES and name not in self.scope.functions:
                    written = self._written(name, child)
            if written is not None:
                written.source_location = child.source_location
                set_child(node, field, key, written)

    def _written(self, metal, node):
        arguments = list(node.arguments or [])
        if metal == "quad_is_first":
            return (
                call(self._helper(metal, "", _is_first_source), [])
                if not arguments
                else None
            )
        if len(arguments) not in ((3, 4) if metal in _FILLS_UP else (1,)):
            return None
        value = wave_operand_type(self.scope, arguments[0])
        spelling = type_spelling(value) if value is not None else None
        if spelling is None or (value.kind == "b" and metal in _PREFIXES):
            return None
        if metal in _FILLS_UP:
            source = _fill_source
            size = A.LiteralNode(4, A.PrimitiveType("uint"))
            if not metal.startswith("quad_"):
                size = A.WaveOpNode("WaveGetLaneCount", [])
            delta, *modulo = (self._as_uint(argument) for argument in arguments[2:])
            arguments = [*arguments[:2], delta, *(modulo or [size])]
        else:
            source = _prefix_source if metal in _PREFIXES else _first_source
        helper = self._helper(
            metal, f"_{spelling}", lambda name: source(name, metal, value, spelling)
        )
        written = call(helper, arguments)
        written.annotations["cgl_rule_type"] = value
        return written

    def _as_uint(self, argument):
        if wave_operand_type(self.scope, argument) == _UINT:
            return argument
        return call("uint", [argument])

    def _helper(self, metal, suffix, source):
        key = f"crossgl_{metal}{suffix}"
        if key not in self.functions:
            name, count = key, 1
            while name in self.taken:
                count += 1
                name = f"{key}_{count}"
            self.taken.add(name)
            self.functions[key] = parse_helper_function(source(name))
        return self.functions[key].name


def lower_metal_lane_functions(program, target) -> int:
    """Write these calls of ``program`` as helper calls in place for ``target``; returns how many helpers it added."""
    target = str(target or "").lower()
    if target in _KEEPING_TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    if not any(
        (isinstance(node, A.FunctionCallNode) and call_name(node) in _NAMES)
        or (isinstance(node, A.WaveOpNode) and node.operation in _MISSING_OPERATIONS)
        for node in program.walk()
    ):
        return 0
    lowering = _LaneFunctions(program, target)
    lowering.run_program()
    program.functions = [
        *lowering.functions.values(),
        *(getattr(program, "functions", None) or []),
    ]
    return len(lowering.functions)
