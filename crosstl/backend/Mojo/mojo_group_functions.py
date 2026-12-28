"""MAX's warp and synchronization functions and index values in CrossGL.

A warp (``max.gpu.primitives.warp``, ``max/mojo/max/gpu/primitives/warp.mojo`` of Mojo 1.2) is a CrossGL subgroup:

- ``lane_id()`` is the lane's index in it, ``warp_id()`` the warp's index in its block and ``WARP_SIZE`` its number of
  lanes. ``sm_id()`` reads NVIDIA's streaming multiprocessor index through ``gl_SMIDNV``.
- ``sum``, ``max``, ``min``, ``prefix_sum``, their ``lane_group_*`` forms and ``reduce`` combine the lanes of the warp,
  as the ``WaveActive*``, ``WaveClustered*`` and ``WavePrefix*`` functions do. A reduction by a function of the
  program is imported when that function returns the sum, product, minimum or maximum of its two parameters.
- the shuffles read a value of another lane. A lane outside the warp is never read: ``shuffle_up`` and
  ``shuffle_down`` then give the caller's own value (PTX ISA, ``shfl.sync``), so the lane is selected before the read.
- ``vote``, ``match_any`` and ``match_all`` return a mask with one bit per lane. ``match_*`` compare bit patterns.

``barrier`` waits for the whole block. ``syncwarp`` waits for the warp, as ``subgroupBarrier`` does. ``fence`` orders
memory accesses. With explicit counters ``s_waitcnt`` waits for memory operations to complete. The default
thresholds are the maximum outstanding counts and impose no wait.
``schedule_barrier`` and ``schedule_group_barrier`` only guide how the AMD compiler orders instructions, so they have
no effect a program can observe. The native Mojo target retains the exact scheduling and wait instructions.

``block.sum``, ``max``, ``min``, ``prefix_sum`` and ``broadcast`` (``max/gpu/primitives/block.mojo``) combine the
values of a whole block, as CrossGL's ``workgroupAdd`` and its relatives do. CrossGL has to know the size of that
workgroup, which their ``block_size`` parameter gives.

MAX's named barriers and bulk-copy groups keep their operands for the Mojo target. Transaction barriers
and cluster operations without a lowering are refused by name.
"""

from __future__ import annotations

from .mojo_sync_calls import SYNC_RULES, amd_sync_rule
from .mojo_value_types import scalar_and_width

__all__ = ["GROUP_RULES", "GROUP_VALUES", "NO_EFFECT"]

_LANE = "WaveGetLaneIndex()"
_LANES = "WaveGetLaneCount()"
# The text of a call that has no effect in CrossGL: the importer writes no statement for it.
NO_EFFECT = ""

GROUP_VALUES = {"WARP_SIZE": (_LANES, "uint")}

_REDUCTIONS = {"sum": "Sum", "product": "Product", "max": "Max", "min": "Min"}


def _value(converter, call, index=0, name="val"):
    """``(text, type, scalar, width)`` of the operand a warp function combines or moves, else ``None``."""
    node = call.argument(index, name)
    kind = converter.declared_value_type(node)
    shape = scalar_and_width(kind)
    if shape is None:
        return None
    return converter.generate_expression(node), kind, *shape


def _unknown(converter, call):
    return converter.refuse_library_call(call, "the type of its operand is not known")


def _whole_vector(text, scalar, width, operation):
    """``val.reduce_add()`` or its minimum or maximum, which ``warp.sum`` takes of a vector first."""
    if width == 1:
        return text
    lanes = [f"{text}.{component}" for component in "xyzw"[:width]]
    result = lanes[0]
    for lane in lanes[1:]:
        result = (
            f"({result} + {lane})"
            if operation == "sum"
            else f"{operation}({result}, {lane})"
        )
    return result


def _reduce(operation, grouped):
    def rule(converter, call):
        operand = _value(converter, call)
        if operand is None:
            return _unknown(converter, call)
        text, kind, scalar, width = operand
        if grouped:
            return _lane_group(converter, call, operation, text, kind)
        if width > 1 and not converter.repeatable(call.arguments[0]):
            return converter.refuse_library_call(
                call,
                "its CrossGL form reads the operand once per component, and the operand calls a function",
            )
        whole = _whole_vector(text, scalar, width, operation)
        return f"WaveActive{_REDUCTIONS[operation]}({whole})", scalar

    return rule


def _lane_group(converter, call, operation, text, kind, first=0):
    """A reduction over the caller's group of ``num_lanes`` consecutive lanes."""
    stride = call.parameter(first + 1, "stride")
    if stride is not None and converter.compile_time_integer(stride) != 1:
        return converter.refuse_library_call(
            call, "CrossGL has no reduction over lanes that are not consecutive"
        )
    lanes = call.parameter(first, "num_lanes")
    if converter.is_warp_size(lanes):
        return f"WaveActive{_REDUCTIONS[operation]}({text})", kind
    count = converter.compile_time_integer(lanes)
    if count is None or count < 1 or count & (count - 1):
        return converter.refuse_library_call(
            call, "its number of lanes is neither the warp's nor a literal power of two"
        )
    return f"WaveClustered{_REDUCTIONS[operation]}({text}, {count}u)", kind


def _reduce_by_function(grouped):
    def rule(converter, call):
        operand = _value(converter, call)
        if operand is None:
            return _unknown(converter, call)
        shuffle = call.parameter(0, "shuffle")
        if getattr(shuffle, "member", getattr(shuffle, "name", None)) != "shuffle_xor":
            return converter.refuse_library_call(
                call, "only a reduction by shuffle_xor combines every lane once"
            )
        function = getattr(call.argument(1, "func"), "name", None)
        operation = converter.combining_operation(function)
        if operation is None:
            return converter.refuse_library_call(
                call,
                f"'{function}' is not a function that returns the sum, product, minimum or maximum of its parameters",
            )
        text, kind = operand[:2]
        if grouped:
            return _lane_group(converter, call, operation, text, kind, first=1)
        return f"WaveActive{_REDUCTIONS[operation]}({text})", kind

    return rule


def _prefix_sum(converter, call):
    operand = _value(converter, call, name="x")
    if operand is None:
        return _unknown(converter, call)
    text, kind, scalar, width = operand
    exclusive = converter.compile_time_bool(
        call.named_parameters.get("exclusive"), False
    )
    if exclusive is None or width != 1:
        return converter.refuse_library_call(
            call, "it is not a scan of a scalar with a literal 'exclusive'"
        )
    intermediate, output = (
        scalar if node is None else converter.compile_time_dtype(node)
        for node in (
            call.parameter(0, "intermediate_type"),
            call.named_parameters.get("output_type"),
        )
    )
    if intermediate is None or output is None:
        return converter.refuse_library_call(call, "its result type is not known")
    if intermediate != scalar:
        text = f"{intermediate}({text})"
    function = "WavePrefixSum" if exclusive else "WavePrefixInclusiveSum"
    text = f"{function}({text})"
    return (text if output == intermediate else f"{output}({text})"), output


def _lane_operand(converter, node):
    """``node``, an unsigned lane or offset, as CrossGL ``uint`` text."""
    if converter.compile_time_integer(node) is not None:
        return f"{converter.compile_time_integer(node)}u"
    text = converter.generate_expression(node)
    return text if converter.expression_type(node) == "uint" else f"uint({text})"


def _shuffle(select):
    def rule(converter, call):
        if len(call.arguments) == 3:
            return converter.refuse_library_call(
                call, "CrossGL shuffles take no lane mask"
            )
        operand = _value(converter, call)
        if operand is None:
            return _unknown(converter, call)
        offset = call.argument(1, "offset")
        if not converter.repeatable(offset):
            return converter.refuse_library_call(
                call,
                "its CrossGL form reads the offset more than once, and the offset calls a function",
            )
        lane = select(_lane_operand(converter, offset))
        return f"WaveReadLaneAt({operand[0]}, {lane})", operand[1]

    return rule


def _up(offset):
    return f"(({_LANE} >= {offset}) ? ({_LANE} - {offset}) : {_LANE})"


def _down(offset):
    return f"((({_LANE} + {offset}) < {_LANES}) ? ({_LANE} + {offset}) : {_LANE})"


def _xor(offset):
    return f"((({_LANE} ^ {offset}) < {_LANES}) ? ({_LANE} ^ {offset}) : {_LANE})"


def _index(offset):
    return offset if offset == "0u" else f"({offset} & ({_LANES} - 1u))"


def _broadcast(converter, call):
    operand = _value(converter, call)
    if operand is None:
        return _unknown(converter, call)
    return f"WaveReadLaneAt({operand[0]}, 0u)", operand[1]


def _mask(converter, call, vector, parameter, index):
    """The lane mask in the ``uvec4`` ``vector`` as MAX's 32- or 64-bit mask type."""
    kind = converter.compile_time_dtype(call.parameter(index, parameter))
    if kind == "uint":
        return f"{vector}.x", "uint"
    return converter.refuse_library_call(call, f"its {parameter} is not DType.uint32")


def _vote(converter, call):
    predicate = call.argument(0, "val")
    if predicate is None:
        return _unknown(converter, call)
    text = converter.generate_expression(predicate)
    return _mask(converter, call, f"WaveActiveBallot({text})", "ret_type", 0)


def _bits(converter, call):
    operand = _value(converter, call, name="value")
    if operand is None or operand[2:] not in {("float", 1), ("int", 1), ("uint", 1)}:
        return None
    return f"floatBitsToUint({operand[0]})" if operand[2] == "float" else operand[0]


def _match_any(converter, call):
    bits = _bits(converter, call)
    if bits is None:
        return converter.refuse_library_call(call, "its operand is not a 32-bit scalar")
    return _mask(converter, call, f"WaveMatch({bits})", "mask_type", 0)


# MAX 26.7, max/gpu/primitives/warp.mojo: match_all compares two votes at
# the requested mask width. For uint32, a disagreement in the upper word
# of an AMD wave64 cannot affect the result. Keep the key in a parameter so
# producing it (including any side effects) happens just once.
_MATCH_ALL = """    uint {name}(uint bits) {{
        uint first = WaveReadLaneFirst(bits);
        uint matched = WaveActiveBallot(bits == first).x;
        uint active = WaveActiveBallot(true).x;
        return matched == active ? active : 0u;
    }}
"""


def _match_all(converter, call):
    bits = _bits(converter, call)
    if bits is None:
        return converter.refuse_library_call(call, "its operand is not a 32-bit scalar")
    if converter.compile_time_dtype(call.parameter(0, "mask_type")) != "uint":
        return converter.refuse_library_call(call, "its mask_type is not DType.uint32")
    functions = ["WaveReadLaneFirst", "WaveActiveBallot"]
    if converter.declared_value_type(call.argument(0, "value")) == "float":
        if converter.is_scoped_value_name("floatBitsToUint"):
            return converter.refuse_library_call(call, "a local hides floatBitsToUint")
        functions.append("floatBitsToUint")
    if any(converter.is_user_defined_function(name) for name in functions):
        return converter.refuse_library_call(
            call, "a function of the program hides a lane operation"
        )
    stem = "mojo_match_all"
    while converter.is_user_defined_function(stem) or converter.is_scoped_value_name(
        stem
    ):
        stem += "_"
    name = converter.library_function(stem, lambda name: _MATCH_ALL.format(name=name))
    return f"{name}(uint({bits}))", "uint"


def _block(function):
    """A MAX function over the whole block as CrossGL's collective over the workgroup, of ``block_size`` threads."""

    def rule(converter, call):
        operand = _value(converter, call)
        if operand is None:
            return _unknown(converter, call)
        text, kind, _, width = operand
        size = converter.compile_time_integer(call.named_parameters.get("block_size"))
        if size is None or size < 1:
            return converter.refuse_library_call(
                call, "its 'block_size' is no literal number"
            )
        if not converter.fix_block_size(size):
            return converter.refuse_library_call(
                call,
                "its 'block_size' fixes the kernel's workgroup size, which needs one kernel, one size and a "
                "block that extends along x only",
            )
        name, extra = function, ""
        if function in {"workgroupAdd", "workgroupMax", "workgroupMin"}:
            # Without ``broadcast`` only thread 0 has the result, and the others' value is not specified.
            broadcast = converter.compile_time_bool(
                call.named_parameters.get("broadcast"), True
            )
            if broadcast is None:
                return converter.refuse_library_call(call, "'broadcast' is no literal")
        elif function == "workgroupInclusiveAdd":
            exclusive = converter.compile_time_bool(
                call.named_parameters.get("exclusive"), False
            )
            if exclusive is None:
                return converter.refuse_library_call(call, "'exclusive' is no literal")
            if exclusive:
                name = "workgroupExclusiveAdd"
        else:
            source = call.argument(1, "src_thread")
            if source is None:
                source = call.named_parameters.get("src_thread")
            number = 0 if source is None else converter.compile_time_integer(source)
            if number is None:
                return converter.refuse_library_call(
                    call, "its source thread is no literal number"
                )
            extra = f", {number}u"
        if width == 1 or name == "workgroupBroadcast":
            return f"{name}({text}{extra})", kind
        return converter.refuse_library_call(call, "its operand is a vector")

    return rule


def _sm_id(converter, call):
    """MAX returns the register as an Int. Preserve signed arithmetic on that value."""
    if (
        call.arguments
        or call.named_arguments
        or call.parameters
        or call.named_parameters
    ):
        return converter.refuse_library_call(call, "sm_id takes no arguments")
    return "int(gl_SMIDNV)", "int"


def _constant(text, kind=None):
    def rule(converter, call):
        if any(not converter.repeatable(node) for node in call.arguments):
            return converter.refuse_library_call(
                call, "an operand it leaves out calls a function"
            )
        return text, kind

    return rule


def _refuse(reason):
    return lambda converter, call: converter.refuse_library_call(call, reason)


_HARDWARE_BARRIER = (
    "it drives a hardware barrier of NVIDIA GPUs that CrossGL does not have"
)

GROUP_RULES = {
    "fence": _constant("memoryBarrier()"),
    "lane_id": _constant(_LANE, "uint"),
    **SYNC_RULES,
    "s_waitcnt": amd_sync_rule(_constant("memoryBarrier()"), idle=_constant(NO_EFFECT)),
    "s_waitcnt_barrier": amd_sync_rule(_constant("barrier()")),
    "schedule_barrier": amd_sync_rule(_constant(NO_EFFECT)),
    "schedule_group_barrier": amd_sync_rule(_constant(NO_EFFECT)),
    "sm_id": _sm_id,
    "syncwarp": _constant("subgroupBarrier()"),
    "warp_id": _constant("gl_SubgroupID", "uint"),
    "warp.broadcast": _broadcast,
    "warp.lane_group_max": _reduce("max", True),
    "warp.lane_group_min": _reduce("min", True),
    "warp.lane_group_reduce": _reduce_by_function(True),
    "warp.lane_group_sum": _reduce("sum", True),
    "warp.match_all": _match_all,
    "warp.match_any": _match_any,
    "warp.max": _reduce("max", False),
    "warp.min": _reduce("min", False),
    "warp.prefix_sum": _prefix_sum,
    "warp.reduce": _reduce_by_function(False),
    "warp.shuffle_down": _shuffle(_down),
    "warp.shuffle_idx": _shuffle(_index),
    "warp.shuffle_up": _shuffle(_up),
    "warp.shuffle_xor": _shuffle(_xor),
    "warp.sum": _reduce("sum", False),
    "warp.vote": _vote,
    "block.broadcast": _block("workgroupBroadcast"),
    "block.max": _block("workgroupMax"),
    "block.min": _block("workgroupMin"),
    "block.prefix_sum": _block("workgroupInclusiveAdd"),
    "block.sum": _block("workgroupAdd"),
    **{
        name: _refuse(_HARDWARE_BARRIER)
        for name in (
            "async_copy_arrive",
            "mbarrier_arrive",
            "mbarrier_arrive_expect_tx_relaxed",
            "mbarrier_arrive_expect_tx_shared",
            "mbarrier_init",
            "mbarrier_test_wait",
            "mbarrier_try_wait_parity_shared",
            "umma_arrive_leader_cta",
            "umma_arrive_peer_cta",
        )
    },
}
