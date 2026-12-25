"""OpenCL C spellings of CrossGL's subgroup operations.

CrossGL spells subgroup operations with HLSL's wave names (:mod:`...wave_operations`), over the active lanes of the
subgroup. OpenCL C 3.0 has them as the ``sub_group_non_uniform_*``, ``sub_group_ballot*``, ``sub_group_shuffle*``,
``sub_group_clustered_*`` and ``sub_group_rotate`` functions of the ``cl_khr_subgroup_*`` extensions (OpenCL C 3.0
section 6.15.17 and the OpenCL Extension Specification), which also act on the active work-items only. Those
functions take scalars, so a vector operand is computed lane by lane in a helper; a vote or predicate returns
``int`` there, which the emitter compares with zero.

``WaveMatch`` has no OpenCL C function: a helper compares the value with every active lane's value, read with
``sub_group_shuffle``, as the GLSL output does without GL_NV_shader_subgroup_partitioned. The shared pass
(:mod:`..semantics.partitioned_waves`) lowers the partitioned reductions and inclusive scans to lane loops before
this generator sees them; Shader Model 6.5's exclusive ``WaveMultiPrefix{Sum,Product,BitAnd,BitOr,BitXor,CountBits}``
scans take a helper of the same form here: every active lane runs one ``sub_group_shuffle`` per lane of the
subgroup and combines, in lane order, the values of the lanes below it that are active and in the partition. The rotations are native (``sub_group_rotate`` and ``sub_group_clustered_rotate``, from
cl_khr_subgroup_rotate). Quad operations have no OpenCL C counterpart and are refused.
"""

from __future__ import annotations

from ..semantics.subgroup_rotations import register_native_wave_rotations
from .opencl_builtins import convert
from .opencl_refusals import refuse
from .opencl_types import BOOL, INT, UINT, spell

__all__ = ["lower_wave_operation"]

register_native_wave_rotations("opencl", ("WaveRotate", "WaveClusteredRotate"))

_REDUCE = {
    "Sum": "add",
    "Product": "mul",
    "Min": "min",
    "Max": "max",
    "BitAnd": "and",
    "BitOr": "or",
    "BitXor": "xor",
}
_LOGICAL = {"and": "logical_and", "or": "logical_or", "xor": "logical_xor"}


def _wave_table():
    table = {}
    for name, op in _REDUCE.items():
        table[f"WaveActive{name}"] = ("sub_group_non_uniform_reduce_", op, 1)
        table[f"WavePrefixInclusive{name}"] = (
            "sub_group_non_uniform_scan_inclusive_",
            op,
            1,
        )
        table[f"WaveClustered{name}"] = ("sub_group_clustered_reduce_", op, 2)
    for name, op in _REDUCE.items():
        if name in ("Sum", "Product"):
            continue
        table[f"WavePrefixExclusive{name}"] = (
            "sub_group_non_uniform_scan_exclusive_",
            op,
            1,
        )
    table["WavePrefixSum"] = ("sub_group_non_uniform_scan_exclusive_", "add", 1)
    table["WavePrefixProduct"] = ("sub_group_non_uniform_scan_exclusive_", "mul", 1)
    return table


_ARITHMETIC = _wave_table()
# Lane reads: the OpenCL C function and the number of lane arguments after the value.
_READS = {
    "WaveReadLaneFirst": ("sub_group_broadcast_first", 0),
    "WaveReadLaneAt": ("sub_group_shuffle", 1),
    "WaveShuffleXor": ("sub_group_shuffle_xor", 1),
    "WaveShuffleUp": ("sub_group_shuffle_up", 1),
    "WaveShuffleDown": ("sub_group_shuffle_down", 1),
    "WaveRotate": ("sub_group_rotate", 1),
    "WaveClusteredRotate": ("sub_group_clustered_rotate", 2),
}
_BALLOT_QUERIES = {
    "WaveBallotBitCount": ("sub_group_ballot_bit_count", UINT),
    "WaveBallotInclusiveBitCount": ("sub_group_ballot_inclusive_scan", UINT),
    "WaveBallotExclusiveBitCount": ("sub_group_ballot_exclusive_scan", UINT),
    "WaveBallotFindLSB": ("sub_group_ballot_find_lsb", UINT),
    "WaveBallotFindMSB": ("sub_group_ballot_find_msb", UINT),
}
_UINT4 = UINT.with_lanes(4)
# Shader Model 6.5's exclusive partitioned scans: name -> (operator, identity).
_MULTI_PREFIX = {
    "WaveMultiPrefixSum": ("+", "0"),
    "WaveMultiPrefixProduct": ("*", "1"),
    "WaveMultiPrefixBitAnd": ("&", "~0"),
    "WaveMultiPrefixBitOr": ("|", "0"),
    "WaveMultiPrefixBitXor": ("^", "0"),
}
_MULTI_PREFIX_NAMES = {"+": "sum", "*": "product", "&": "and", "|": "or", "^": "xor"}


def lower_wave_operation(gen, operation, arguments):
    """The OpenCL C text and type of the CrossGL subgroup operation ``operation`` on ``arguments`` (nodes)."""
    if not gen.in_compute:
        refuse(f"subgroup: {operation} outside a compute kernel")
    rendered = [gen.expression(argument) for argument in arguments]
    count = len(rendered)

    def arity(expected):
        if count != expected:
            refuse(f"subgroup: {operation} takes {expected} arguments, not {count}")

    if operation == "WaveGetLaneIndex":
        arity(0)
        return "((uint)(get_sub_group_local_id()))", UINT
    if operation == "WaveGetLaneCount":
        arity(0)
        # The width: the last subgroup of a workgroup may have fewer lanes.
        return "((uint)(get_max_sub_group_size()))", UINT
    if operation == "WaveIsFirstLane":
        arity(0)
        return "(sub_group_elect() != 0)", BOOL
    if operation in ("WaveActiveAllTrue", "WaveActiveAnyTrue"):
        arity(1)
        predicate = _predicate(*rendered[0])
        function = (
            "sub_group_non_uniform_all"
            if operation.endswith("AllTrue")
            else "sub_group_non_uniform_any"
        )
        return f"({function}({predicate}) != 0)", BOOL
    if operation == "WaveActiveAllEqual":
        arity(1)
        text, t = rendered[0]
        if not t.is_scalar:
            refuse(
                "subgroup: WaveActiveAllEqual of a vector has no OpenCL C lowering yet"
            )
        if t.is_bool:
            text, t = f"((int)({text}))", INT
        _check_scalar_type(t, operation)
        return f"(sub_group_non_uniform_all_equal({text}) != 0)", BOOL
    if operation in ("WaveActiveBallot",):
        arity(1)
        return f"sub_group_ballot({_predicate(*rendered[0])})", _UINT4
    if operation in ("WaveActiveCountBits", "WavePrefixCountBits"):
        arity(1)
        ballot = f"sub_group_ballot({_predicate(*rendered[0])})"
        function = (
            "sub_group_ballot_bit_count"
            if operation == "WaveActiveCountBits"
            else ("sub_group_ballot_exclusive_scan")
        )
        return f"{function}({ballot})", UINT
    if operation == "WaveInverseBallot":
        arity(1)
        return f"(sub_group_inverse_ballot({_ballot(*rendered[0])}) != 0)", BOOL
    if operation == "WaveBallotBitExtract":
        arity(2)
        lane = convert(rendered[1][0], rendered[1][1], UINT)
        return (
            f"(sub_group_ballot_bit_extract({_ballot(*rendered[0])}, {lane}) != 0)",
            BOOL,
        )
    if operation == "WaveMatch":
        arity(1)
        text, t = rendered[0]
        if t.is_value and t.is_bool:
            if t.is_vector:
                refuse("subgroup: WaveMatch of a bool vector")
            text, t = f"((int)({text}))", INT
        _check_scalar_type(t, operation)
        helper = gen.require_built_helper(
            ("wave_match", spell(t)), lambda: _match_helper(t)
        )
        return f"{helper}({text})", _UINT4
    if operation == "WaveMultiPrefixCountBits":
        arity(2)
        predicate = _predicate(*rendered[0])
        value = (f"(({predicate}) ? 1u : 0u)", UINT)
        helper = gen.require_built_helper(
            ("multi_prefix", "+", "uint"), lambda: _multi_prefix_helper("+", "0", UINT)
        )
        return f"{helper}({value[0]}, {_ballot(*rendered[1])})", UINT
    if operation in _MULTI_PREFIX:
        arity(2)
        op, identity = _MULTI_PREFIX[operation]
        text, t = rendered[0]
        mask = _ballot(*rendered[1])
        if t.is_value and t.is_bool:
            if op not in ("&", "|", "^") or t.is_vector:
                refuse(f"subgroup: {operation} of a bool value")
            helper = gen.require_built_helper(
                ("multi_prefix", op, "int"),
                lambda: _multi_prefix_helper(op, "~0" if op == "&" else "0", INT),
            )
            return f"({helper}(((int)({text})) & 1, {mask}) != 0)", BOOL
        _check_scalar_type(t, operation)
        if op in ("&", "|", "^") and not t.is_integer:
            refuse(f"subgroup: {operation} takes integer or bool operands")
        helper = gen.require_built_helper(
            ("multi_prefix", op, spell(t)),
            lambda: _multi_prefix_helper(op, identity, t),
        )
        return f"{helper}({text}, {mask})", t
    if operation in _BALLOT_QUERIES:
        arity(1)
        function, result = _BALLOT_QUERIES[operation]
        return f"{function}({_ballot(*rendered[0])})", result
    if operation in _ARITHMETIC:
        prefix, op, expected = _ARITHMETIC[operation]
        arity(expected)
        text, t = rendered[0]
        extras = []
        if expected == 2:
            size = gen.constant_int(arguments[1])
            if size is None or size <= 0 or size & (size - 1):
                refuse(
                    f"subgroup: the cluster size of {operation} is not a constant power of two"
                )
            extras.append(f"{size}u")
        if t.is_value and t.value.kind == "b":
            if op not in _LOGICAL or not t.is_scalar:
                refuse(f"subgroup: {operation} of a bool value")
            return f"({prefix}{_LOGICAL[op]}({', '.join([text, *extras])}) != 0)", BOOL
        if op in ("and", "or", "xor") and not t.is_integer:
            refuse(f"subgroup: {operation} takes integer or bool operands")
        return _lanewise(gen, f"{prefix}{op}", text, t, operation, constants=extras)
    if operation in _READS:
        function, lanes = _READS[operation]
        arity(1 + lanes)
        text, t = rendered[0]
        lane_arguments, constants = [], []
        for position, (lane_text, lane_type) in enumerate(rendered[1:]):
            if not (lane_type.is_scalar and lane_type.is_integer):
                refuse(
                    f"subgroup: a lane argument of {operation} is not an integer scalar"
                )
            if operation == "WaveClusteredRotate" and position == 1:
                size = gen.constant_int(arguments[2])
                if size is None or size <= 0 or size & (size - 1):
                    refuse(
                        "subgroup: the cluster size of WaveClusteredRotate is not a constant power of two"
                    )
                constants.append(f"{size}u")
                continue
            target = INT if function.endswith("rotate") else UINT
            lane_arguments.append((convert(lane_text, lane_type, target), target))
        if t.is_value and t.is_bool:
            if t.is_vector:
                refuse(f"subgroup: {operation} of a bool vector")
            inner, _ = _lanewise(
                gen,
                function,
                f"((int)({text}))",
                INT,
                operation,
                lane_arguments,
                constants,
            )
            return f"({inner} != 0)", BOOL
        return _lanewise(gen, function, text, t, operation, lane_arguments, constants)
    refuse(f"subgroup: {operation} has no OpenCL C lowering")


def _predicate(text, t):
    if t.is_bool and t.is_scalar:
        return text
    if t.is_scalar and t.is_integer:
        return f"(({text}) != 0)"
    refuse("subgroup: a predicate is not a bool or integer scalar")


def _ballot(text, t):
    if t != _UINT4:
        refuse("subgroup: a ballot argument is not a uvec4")
    return text


def _check_scalar_type(t, operation):
    if not t.is_value or t.is_bool:
        refuse(f"subgroup: {operation} of a {t.kind} value")
    if t.value.kind not in ("i", "u", "f"):
        refuse(f"subgroup: {operation} of a {t.kind} value")


def _lanewise(gen, function, text, t, operation, arguments=(), constants=()):
    """``function`` of ``text`` and ``arguments`` (``(text, type)`` pairs) with the literal ``constants`` last.

    A scalar is a direct call; a vector calls a helper that applies ``function`` to each lane.
    """
    _check_scalar_type(t, operation)
    texts = [argument for argument, _ in arguments]
    if t.is_scalar:
        return f"{function}({', '.join([text, *texts, *constants])})", t
    argument_types = [a for _, a in arguments]
    key = (
        "lanewise",
        function,
        spell(t),
        tuple(spell(a) for a in argument_types),
        tuple(constants),
    )
    helper = gen.require_built_helper(
        key, lambda: lanewise_helper(function, t, argument_types, constants)
    )
    return f"{helper}({', '.join([text, *texts])})", t


def lanewise_helper(function, t, argument_types, constants):
    """The name and definition of a helper applying the scalar OpenCL C ``function`` to each lane of ``t``."""
    T = spell(t)
    parameters = [f"{T} v"] + [f"{spell(a)} a{i}" for i, a in enumerate(argument_types)]
    trailing = [f"a{i}" for i in range(len(argument_types))] + list(constants)
    lanes = ", ".join(
        f"{function}({', '.join([f'v.s{i}', *trailing])})" for i in range(t.lanes)
    )
    name = f"cgl_{function}_{T}" + "".join(f"_{c.rstrip('u')}" for c in constants)
    return (
        name,
        f"{T} {name}({', '.join(parameters)}) {{\n    return ({T})({lanes});\n}}",
    )


def _match_helper(t):
    """The name and definition of the ``WaveMatch`` helper for operands of type ``t``: the mask of the active
    lanes whose value equals the calling lane's, lane ``i`` at bit ``i % 32`` of component ``i / 32``.

    Every active lane reads every lane's value before comparing, so each ``sub_group_shuffle`` runs in all of them.
    """
    T = spell(t)
    name = f"cgl_wave_match_{T}"
    if t.is_scalar:
        read, same = "sub_group_shuffle(value, lane)", "other == value"
    else:
        read = (
            f"({T})("
            + ", ".join(f"sub_group_shuffle(value.s{i}, lane)" for i in range(t.lanes))
            + ")"
        )
        same = "all(other == value)"
    return name, (
        f"uint4 {name}({T} value) {{\n"
        "    uint4 active = sub_group_ballot(1);\n"
        "    uint4 result = (uint4)(0u);\n"
        "    for (uint lane = 0u; lane < get_sub_group_size(); ++lane) {\n"
        f"        {T} other = {read};\n"
        f"        if (sub_group_ballot_bit_extract(active, lane) && {same}) {{\n"
        "            uint bit = 1u << (lane & 31u);\n"
        "            if (lane < 32u) {\n"
        "                result.x |= bit;\n"
        "            } else if (lane < 64u) {\n"
        "                result.y |= bit;\n"
        "            } else if (lane < 96u) {\n"
        "                result.z |= bit;\n"
        "            } else {\n"
        "                result.w |= bit;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return result;\n"
        "}"
    )


def _multi_prefix_helper(op, identity, t):
    """The name and definition of the exclusive partitioned scan with the C operator ``op`` over ``t`` values."""
    T = spell(t)
    name = f"cgl_wave_multi_prefix_{_MULTI_PREFIX_NAMES[op]}_{T}"
    if t.is_scalar:
        start = f"({T})({identity})"
        read = "sub_group_shuffle(value, lane)"
    else:
        scalar = spell(t.scalar())
        start = f"({T})(({scalar})({identity}))"
        read = (
            f"({T})("
            + ", ".join(f"sub_group_shuffle(value.s{i}, lane)" for i in range(t.lanes))
            + ")"
        )
    return name, (
        f"{T} {name}({T} value, uint4 mask) {{\n"
        "    uint4 active = sub_group_ballot(1);\n"
        "    uint self = get_sub_group_local_id();\n"
        f"    {T} result = {start};\n"
        "    for (uint lane = 0u; lane < get_sub_group_size(); ++lane) {\n"
        f"        {T} other = {read};\n"
        "        if (lane < self && sub_group_ballot_bit_extract(active, lane) && sub_group_ballot_bit_extract(mask, lane)) {\n"
        f"            result = result {op} other;\n"
        "        }\n"
        "    }\n"
        "    return result;\n"
        "}"
    )
