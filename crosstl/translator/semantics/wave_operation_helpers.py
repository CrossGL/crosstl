"""Wave operations a target has no function for, computed from the operations it has.

WGSL's subgroup built-in functions are the reductions, the sum and product scans, the ballot, the votes and the lane
reads. :func:`lower_missing_wave_operations` writes CrossGL's other wave operations with those:

- A scan with ``min``, ``max`` or a bitwise operator is the scan over the partition of all lanes, and a clustered
  reduction the reduction over the partition of the lanes of its cluster, whose mask a helper function gives.
  :mod:`.partitioned_waves` computes both with a loop over the lanes. Shader Model 6.5's exclusive scans
  (``WaveMultiPrefixSum``) go the same way, and ``WaveMultiPrefixCountBits`` sums ones and zeros.
- ``WaveActiveAllEqual`` compares every lane's value with the first active lane's.
- ``WaveMatch`` compares the value of each active lane with the calling lane's.
- The arithmetic on ballots (``WaveBallotBitCount``) works on the four words of the mask, of which only the bits below
  the subgroup size count.
- The masks of the lanes below, above or at the calling lane (``gl_SubgroupLtMask``) are made from the lane number.
- ``QuadAll`` and ``QuadAny`` read the condition of the other three lanes of the quad, and ``QuadActiveSum`` is the
  sum over a cluster of four.

CUDA's and HIP's shuffles take scalars only, so there an operation on a vector becomes a helper function that applies it
to each component. They have the scans and the relative shuffles as well, but no bitwise reduction of ``bool``, which
becomes one of zeros and ones.

Every target but HLSL also reads the number of a wave in its thread group and the count of them (Shader Model 6.10's
``GetGroupWaveIndex()`` and ``GetGroupWaveCount()``) as the built-in inputs ``gl_SubgroupID`` and ``gl_NumSubgroups``.

An operand is an argument of a function, so it is evaluated once. An operation whose operand type is not known, or
whose arguments are not the ones CrossGL defines, stays, and the generator refuses it.
"""

from __future__ import annotations

import functools

from .. import ast as A
from ..wave_operations import (
    WAVE_BALLOT_BIT_OPERATIONS,
    WAVE_CLUSTERED_OPERATIONS,
    WAVE_EXTENDED_PREFIX_OPERATIONS,
)
from .hub_types import HubType, call_name
from .lane_reads import (
    LANE_READ_TYPES,
    lane_read,
    parse_helper_function,
    type_spelling,
    wave_operand_type,
    wave_operation_names,
)
from .logical_wave_operations import write_logical_wave_operations
from .partitioned_waves import lower_partitioned_wave_operations
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker
from .subgroup_rotations import lower_wave_rotations
from .wide_lane_moves import move_wide_lanes_as_words

__all__ = ["lower_missing_wave_operations", "lower_wave_helpers"]

# Slang has every operation but the arithmetic on ballots.
_TARGETS = frozenset({"wgsl", "slang"})
_SCALAR_TARGETS = frozenset({"cuda", "hip"})
_HLSL_TARGETS = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
_GROUP_WAVE_INPUTS = {
    "GetGroupWaveIndex": "gl_SubgroupID",
    "GetGroupWaveCount": "gl_NumSubgroups",
}
_OPERATORS = {
    "sum": "Sum",
    "product": "Product",
    "min": "Min",
    "max": "Max",
    "and": "BitAnd",
    "or": "BitOr",
    "xor": "BitXor",
}
_UINT = HubType("u", 32)

_BELOW = "crossgl_lanes_below"
_CLUSTER = "crossgl_cluster_lanes"
_RANGE = "crossgl_lanes_between"
# Helper -> the helpers it calls, and its source.
_HELPERS = {
    # The lanes with a lower index than ``count``.
    _BELOW: (
        (),
        """uvec4 crossgl_lanes_below(uint count) {
    uvec4 mask = uvec4(0u);
    for (uint word = 0u; word < 4u; word++) {
        uint first = word * 32u;
        if (count >= first + 32u) {
            mask[word] = 0xffffffffu;
        } else if (count > first) {
            mask[word] = (1u << (count - first)) - 1u;
        }
    }
    return mask;
}
""",
    ),
    # The lanes of the calling lane's cluster of ``size`` lanes, a power of two.
    _CLUSTER: (
        (_BELOW,),
        """uvec4 crossgl_cluster_lanes(uint size) {
    uint first = WaveGetLaneIndex() & ~(size - 1u);
    return crossgl_lanes_below(first + size) & ~crossgl_lanes_below(first);
}
""",
    ),
    # The lanes from ``first`` up to, but not including, ``end``.
    _RANGE: (
        (_BELOW,),
        """uvec4 crossgl_lanes_between(uint first, uint end) {
    return crossgl_lanes_below(end) & ~crossgl_lanes_below(first);
}
""",
    ),
    "crossgl_WaveBallotBitCount": (
        (_BELOW,),
        """uint crossgl_WaveBallotBitCount(uvec4 mask, uint lanes) {
    uvec4 bits = uvec4(bitCount(mask & crossgl_lanes_below(lanes)));
    return bits.x + bits.y + bits.z + bits.w;
}
""",
    ),
    "crossgl_WaveBallotFindLSB": (
        (_BELOW,),
        """uint crossgl_WaveBallotFindLSB(uvec4 mask, uint lanes) {
    uvec4 bits = mask & crossgl_lanes_below(lanes);
    uint word = bits.x != 0u ? 0u : (bits.y != 0u ? 1u : (bits.z != 0u ? 2u : 3u));
    return word * 32u + uint(findLSB(bits[word]));
}
""",
    ),
    "crossgl_WaveBallotFindMSB": (
        (_BELOW,),
        """uint crossgl_WaveBallotFindMSB(uvec4 mask, uint lanes) {
    uvec4 bits = mask & crossgl_lanes_below(lanes);
    uint word = bits.w != 0u ? 3u : (bits.z != 0u ? 2u : (bits.y != 0u ? 1u : 0u));
    return word * 32u + uint(findMSB(bits[word]));
}
""",
    ),
    "crossgl_WaveBallotBitExtract": (
        (),
        """bool crossgl_WaveBallotBitExtract(uvec4 mask, uint lane) {
    return ((mask[(lane >> 5u) & 3u] >> (lane & 31u)) & 1u) != 0u;
}
""",
    ),
    # Every lane of the quad reads every value, whatever the first ones are.
    "crossgl_QuadAll": (
        (),
        """bool crossgl_QuadAll(bool value) {
    bool x = QuadReadAcrossX(value);
    bool y = QuadReadAcrossY(value);
    bool diagonal = QuadReadAcrossDiagonal(value);
    return value && x && y && diagonal;
}
""",
    ),
    "crossgl_QuadAny": (
        (),
        """bool crossgl_QuadAny(bool value) {
    bool x = QuadReadAcrossX(value);
    bool y = QuadReadAcrossY(value);
    bool diagonal = QuadReadAcrossDiagonal(value);
    return value || x || y || diagonal;
}
""",
    ),
}
# Ballot operation -> the helper, and its second operand, as :func:`_bound` names it.
_BALLOTS = {
    "WaveBallotBitCount": ("crossgl_WaveBallotBitCount", "count"),
    "WaveBallotInclusiveBitCount": ("crossgl_WaveBallotBitCount", "next"),
    "WaveBallotExclusiveBitCount": ("crossgl_WaveBallotBitCount", "lane"),
    "WaveBallotFindLSB": ("crossgl_WaveBallotFindLSB", "count"),
    "WaveBallotFindMSB": ("crossgl_WaveBallotFindMSB", "count"),
    "WaveInverseBallot": ("crossgl_WaveBallotBitExtract", "lane"),
}
# Built-in mask -> its first lane and the lane after its last, as :func:`_bound` names them.
_MASKS = {
    "gl_SubgroupEqMask": ("lane", "next"),
    "gl_SubgroupGeMask": ("lane", "count"),
    "gl_SubgroupGtMask": ("next", "count"),
    "gl_SubgroupLeMask": ("zero", "next"),
    "gl_SubgroupLtMask": ("zero", "lane"),
}


def _bound(name):
    if name == "zero":
        return _unsigned(0)
    if name == "count":
        return A.WaveOpNode("WaveGetLaneCount", [])
    lane = A.WaveOpNode("WaveGetLaneIndex", [])
    return lane if name == "lane" else A.BinaryOpNode(lane, "+", _unsigned(1))


def _equal(value: HubType, left, right):
    """CrossGL source that compares two values of one type."""
    if value.lanes == 1:
        return f"{left} == {right}"
    return " && ".join(f"{left}.{c} == {right}.{c}" for c in "xyzw"[: value.lanes])


def _all_equal_source(name, value, spelling):
    return f"""bool {name}({spelling} value) {{
    {spelling} first = WaveReadLaneFirst(value);
    return WaveActiveAllTrue({_equal(value, "value", "first")});
}}
"""


def _match_source(name, value, spelling):
    return f"""uvec4 {name}({spelling} value) {{
    uvec4 active = WaveActiveBallot(true);
    uvec4 mask = uvec4(0u);
    uint count = WaveGetLaneCount();
    for (uint lane = 0u; lane < count; lane++) {{
        {spelling} other = {lane_read(value, spelling)};
        if ({_equal(value, "value", "other")}) {{
            mask[(lane >> 5u) & 3u] |= 1u << (lane & 31u);
        }}
    }}
    return mask & active;
}}
"""


def _joined_source(operation, result, operator, name, value, spelling):
    """A helper that joins the results of ``operation`` on the components of its vector."""
    results = f" {operator} ".join(
        f"{operation}(value.{component})" for component in "xyzw"[: value.lanes]
    )
    return f"""{result} {name}({spelling} value) {{
    return {results};
}}
"""


_TYPED = {"WaveActiveAllEqual": _all_equal_source, "WaveMatch": _match_source}
_TYPED_BY_COMPONENT = {
    "WaveActiveAllEqual": functools.partial(
        _joined_source, "WaveActiveAllEqual", "bool", "&&"
    ),
    "WaveMatch": functools.partial(_joined_source, "WaveMatch", "uvec4", "&"),
}


# Operations that treat each component of a vector alone -> the parameters after the value.
_BY_COMPONENT = {
    **{f"WaveActive{operator}": () for operator in _OPERATORS.values()},
    **{f"WavePrefix{operator}": () for operator in ("Sum", "Product")},
    **{f"WavePrefixInclusive{operator}": () for operator in ("Sum", "Product")},
    **{operation: () for operation in WAVE_EXTENDED_PREFIX_OPERATIONS},
    **{f"QuadReadAcross{axis}": () for axis in ("X", "Y", "Diagonal")},
    **{
        f"WaveMultiPrefix{operator}": ("uvec4 mask",)
        for operator in ("Sum", "Product", "BitAnd", "BitOr", "BitXor")
    },
    **{
        f"WaveMulti{scope}{operator}": ("uvec4 mask",)
        for scope in ("", "PrefixInclusive")
        for operator in _OPERATORS.values()
    },
    **{f"WaveMultiPrefixExclusive{name}": ("uvec4 mask",) for name in ("Min", "Max")},
    "WaveReadLaneFirst": (),
    "WaveReadLaneAt": ("uint lane",),
    "QuadReadLaneAt": ("uint lane",),
    "WaveRotate": ("uint delta",),
    "WaveClusteredRotate": ("uint delta", "uint size"),
}


def _by_component_source(operation, name, value, spelling):
    parameters = _BY_COMPONENT[operation]
    declared = "".join(f", {parameter}" for parameter in parameters)
    passed = "".join(f", {parameter.split()[-1]}" for parameter in parameters)
    results = ", ".join(
        f"{operation}(value.{component}{passed})" for component in "xyzw"[: value.lanes]
    )
    return f"""{spelling} {name}({spelling} value{declared}) {{
    return {spelling}({results});
}}
"""


def _warp_type(value):
    """The CrossGL spelling of ``value``'s type, for vectors of ``bool`` and of narrow integers as well."""
    if value.kind == "b":
        return "bool" if value.lanes == 1 else f"bvec{value.lanes}"
    if value.kind in "iu" and value.bits < 32:
        name = f"{'u' if value.kind == 'u' else ''}int{value.bits}_t"
        return name if value.lanes == 1 else f"{value.kind}{value.bits}vec{value.lanes}"
    return type_spelling(value)


def _unsigned(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _every_lane():
    return call("uvec4", [_unsigned(0xFFFFFFFF)])


# Shuffles by a distance or a mask -> the operator that gives the lane they read.
_RELATIVE_SHUFFLES = {
    "WaveShuffleXor": "^",
    "WaveShuffleUp": "-",
    "WaveShuffleDown": "+",
}
# Operations that CUDA's and HIP's generators write for scalars; ``WaveActiveAllEqual`` of a vector has a helper.
_WARP_OPERATIONS = frozenset(
    {*_BY_COMPONENT, *_RELATIVE_SHUFFLES, "WaveMultiPrefixCountBits"}
)


class _MissingWaveOperations(ScopedWalker):
    infers_locals = True

    def __init__(self, program, target):
        super().__init__(program)
        self.warps = target in _SCALAR_TARGETS
        # Warps shuffle 32-bit and 64-bit values, and CUDA's 16-bit floats too.
        self.narrow_kinds = "f" if target == "cuda" else ""
        ballots_only = target == "slang"
        self.ballots_only = ballots_only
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
            if isinstance(child, A.WaveOpNode):
                written = self._written(child.operation, list(child.arguments or []))
            elif isinstance(child, A.IdentifierNode) and self._is_mask(child.name):
                bounds = [_bound(name) for name in _MASKS[child.name]]
                written = call(self._helper(_RANGE), bounds)
            else:
                continue
            if written is not None:
                written.source_location = getattr(child, "source_location", None)
                set_child(node, field, key, written)

    def _is_mask(self, name):
        if self.ballots_only:
            return False
        return name in _MASKS and not self.scope.is_declared(name)

    def _written(self, operation, arguments):
        if self.warps:
            written = self._warp_operation(operation, arguments)
            if written is not None or operation in _WARP_OPERATIONS:
                return written
        if self.ballots_only and operation not in WAVE_BALLOT_BIT_OPERATIONS:
            return None
        if operation == "WaveMultiPrefixCountBits" and len(arguments) == 2:
            ones = A.TernaryOpNode(arguments[0], _unsigned(1), _unsigned(0))
            return A.WaveOpNode("WaveMultiPrefixSum", [ones, arguments[1]])
        if operation in WAVE_EXTENDED_PREFIX_OPERATIONS and len(arguments) == 1:
            operator, inclusive = WAVE_EXTENDED_PREFIX_OPERATIONS[operation]
            scope = "Inclusive" if inclusive else "Exclusive"
            if not inclusive and operator in {"and", "or", "xor"}:
                # Shader Model 6.5's name of the exclusive scan.
                scope = ""
            name = f"WaveMultiPrefix{scope}{_OPERATORS[operator]}"
            return A.WaveOpNode(name, [arguments[0], _every_lane()])
        if operation in WAVE_CLUSTERED_OPERATIONS and len(arguments) == 2:
            operator = WAVE_CLUSTERED_OPERATIONS[operation]
            return self._cluster(operator, arguments[0], self._as_uint(arguments[1]))
        if operation == "QuadActiveSum" and len(arguments) == 1:
            return self._cluster("sum", arguments[0], _unsigned(4))
        if operation in {"QuadAll", "QuadAny"} and len(arguments) == 1:
            return call(self._helper(f"crossgl_{operation}"), arguments)
        if WAVE_BALLOT_BIT_OPERATIONS.get(operation) == len(arguments):
            return self._ballot(operation, arguments)
        if operation in _TYPED and len(arguments) == 1:
            return self._typed(operation, arguments)
        return None

    def _as_uint(self, argument):
        if wave_operand_type(self.scope, argument) == _UINT:
            return argument
        return call("uint", [argument])

    def _cluster(self, operator, value, size):
        lanes = call(self._helper(_CLUSTER), [size])
        operation, arguments = f"WaveMulti{_OPERATORS[operator]}", [value, lanes]
        written = self._by_component(operation, arguments) if self.warps else None
        return written or A.WaveOpNode(operation, arguments)

    def _ballot(self, operation, arguments):
        if operation == "WaveBallotBitExtract":
            helper = "crossgl_WaveBallotBitExtract"
            return call(
                self._helper(helper), [arguments[0], self._as_uint(arguments[1])]
            )
        helper, lanes = _BALLOTS[operation]
        return call(self._helper(helper), [*arguments, _bound(lanes)])

    def _typed(self, operation, arguments):
        value = wave_operand_type(self.scope, arguments[0])
        if self.warps and value is not None:
            worked = self._worked_type(operation, value)
            if worked != value:
                value, arguments = worked, [call(_warp_type(worked), arguments)]
            if value.lanes == 1:
                return A.WaveOpNode(operation, arguments)
            source = _TYPED_BY_COMPONENT[operation]
            return self._call(operation, arguments, value, _warp_type(value), source)
        spelling = type_spelling(value) if value is not None else None
        if spelling is None or (value.kind, value.bits) not in LANE_READ_TYPES:
            return None
        return self._call(operation, arguments, value, spelling, _TYPED[operation])

    def _warp_operation(self, operation, arguments):
        """``operation`` as CUDA and HIP can have it, or ``None`` where it needs no such change."""
        if operation in _RELATIVE_SHUFFLES and len(arguments) == 2:
            lane = A.BinaryOpNode(
                A.WaveOpNode("WaveGetLaneIndex", []),
                _RELATIVE_SHUFFLES[operation],
                self._as_uint(arguments[1]),
            )
            operation, arguments = "WaveReadLaneAt", [arguments[0], lane]
            return self._by_component(operation, arguments) or A.WaveOpNode(
                operation, arguments
            )
        value = wave_operand_type(self.scope, arguments[0]) if arguments else None
        if value is None or operation not in _BY_COMPONENT:
            return None
        worked = self._worked_type(operation, value)
        if worked == value:
            return self._by_component(operation, arguments)
        numbers = [call(_warp_type(worked), [arguments[0]]), *arguments[1:]]
        whole = self._by_component(operation, numbers, worked)
        return call(_warp_type(value), [whole or A.WaveOpNode(operation, numbers)])

    def _worked_type(self, operation, value):
        """The type in which a warp computes ``operation`` on ``value``."""
        if value.kind == "b" and "Bit" in operation:
            return HubType("u", 32, value.lanes)
        if value.kind in f"b{self.narrow_kinds}" or value.bits >= 32:
            return value
        return HubType(value.kind, 32, value.lanes)

    def _by_component(self, operation, arguments, value=None):
        parameters = _BY_COMPONENT.get(operation)
        if parameters is None or len(arguments) != 1 + len(parameters):
            return None
        value = value or wave_operand_type(self.scope, arguments[0])
        spelling = _warp_type(value) if value is not None else None
        if spelling is None or value.lanes == 1:
            return None
        source = functools.partial(_by_component_source, operation)
        return self._call(operation, arguments, value, spelling, source)

    def _call(self, operation, arguments, value, spelling, source):
        key = f"crossgl_{operation}_{spelling}"
        if key not in self.functions:
            name = self._fresh(key)
            self.functions[key] = parse_helper_function(source(name, value, spelling))
        return call(self.functions[key].name, arguments)

    def _fresh(self, stem):
        name, suffix = stem, 1
        while name in self.taken:
            suffix += 1
            name = f"{stem}_{suffix}"
        self.taken.add(name)
        return name

    def _helper(self, key):
        if key not in self.functions:
            needs, source = _HELPERS[key]
            for needed in needs:
                self._helper(needed)
                source = source.replace(f"{needed}(", f"{self.functions[needed].name}(")
            source = source.replace(f"{key}(", f"{self._fresh(key)}(", 1)
            self.functions[key] = parse_helper_function(source)
        return self.functions[key].name


def _name_group_wave_inputs(program):
    """Write the calls of Shader Model 6.10's two functions as reads of the built-in inputs."""
    declared = {
        node.name for node in program.walk() if isinstance(node, A.FunctionNode)
    }
    for node in list(program.walk()):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.FunctionCallNode) or child.arguments:
                continue
            name = call_name(child)
            if name in _GROUP_WAVE_INPUTS and name not in declared:
                set_child(node, field, key, A.IdentifierNode(_GROUP_WAVE_INPUTS[name]))


def lower_missing_wave_operations(program, target) -> int:
    """Write the wave operations of ``program`` that ``target`` lacks in place; returns how many helpers it added."""
    target = str(target or "").lower()
    if not isinstance(program, A.ShaderNode):
        return 0
    if target not in _HLSL_TARGETS | {"cgl"} and any(
        isinstance(node, A.FunctionCallNode) and call_name(node) in _GROUP_WAVE_INPUTS
        for node in program.walk()
    ):
        _name_group_wave_inputs(program)
    if target not in _TARGETS | _SCALAR_TARGETS:
        return 0
    if not any(
        isinstance(node, A.WaveOpNode) or getattr(node, "name", None) in _MASKS
        for node in program.walk()
    ):
        return 0
    lowering = _MissingWaveOperations(program, target)
    lowering.run_program()
    program.functions = [
        *lowering.functions.values(),
        *(getattr(program, "functions", None) or []),
    ]
    return len(lowering.functions)


def lower_wave_helpers(program, target) -> None:
    """Share the search for partitions, rotations and wide lane reads until a helper changes the tree."""
    if not isinstance(program, A.ShaderNode):
        return
    operations = set(wave_operation_names(program))
    # A new helper may read another lane's 64-bit value. Search the new
    # program in the remaining passes as soon as any helper was added.
    if lower_partitioned_wave_operations(program, target, operations=operations):
        operations = None
    if lower_wave_rotations(program, target, operations=operations):
        operations = None
    # Slang's logical conversion keeps the operation name and changes
    # only the operand and result types.
    write_logical_wave_operations(program, target)
    move_wide_lanes_as_words(program, target, operations=operations)
