"""Check a bounded scalar conversion called by a DXC stage wrapper."""

import math
import operator
import struct

from .vulkan_vertices import IndirectOutput

_UINT = ("OpTypeInt", ["32", "0"])
_FLOAT = ("OpTypeFloat", ["32"])
_BINARY = {
    "OpIEqual": operator.eq,
    "OpINotEqual": operator.ne,
    "OpULessThanEqual": operator.le,
    "OpUGreaterThan": operator.gt,
    "OpBitwiseAnd": operator.and_,
    "OpBitwiseOr": operator.or_,
    "OpIAdd": operator.add,
    "OpISub": operator.sub,
    "OpShiftLeftLogical": operator.lshift,
    "OpShiftRightLogical": operator.rshift,
}


def _run(rows, definitions, group_slot, group):
    """Follow a single path. Skip only forward branches and reject unknown data."""
    values = {group_slot: group}
    jump = None
    result = None

    def read(key):
        if key in values:
            return values[key]
        op, args = definitions[key]
        if op == "OpConstant":
            if definitions[args[0]] == _FLOAT:
                return float(args[1])
            if definitions[args[0]] == _UINT:
                return int(args[1])
        raise IndirectOutput("Unknown mesh conversion operand")

    for key, op, args in rows:
        if op == "OpLabel" and key == jump:
            jump = None
        if op in ("OpLabel", "OpVariable", "OpSelectionMerge"):
            continue
        if jump or result is not None:
            continue
        if op == "OpLoad":
            values[key] = read(args[1])
        elif op == "OpStore":
            values[args[0]] = read(args[1])
        elif op == "OpExtInst":
            values[key] = (read(args[3]).bit_length() - 1) & 0xFFFFFFFF
        elif op == "OpBitcast":
            values[key] = struct.unpack("<f", struct.pack("<I", read(args[1])))[0]
        elif op == "OpBranch":
            jump = args[0]
        elif op == "OpBranchConditional":
            jump = args[1] if read(args[0]) else args[2]
        elif op == "OpReturnValue":
            result = read(args[0])
        elif op == "OpLogicalNot":
            values[key] = not read(args[1])
        else:
            a, b = read(args[1]), read(args[2])
            if op.startswith("OpShift") and not 0 <= b < 32:
                raise IndirectOutput("Unbounded mesh conversion shift")
            values[key] = _BINARY[op](a, b) & 0xFFFFFFFF
    if not isinstance(result, float) or not math.isfinite(result):
        raise IndirectOutput("Unproven mesh coordinate")
    return result


def _check_body(rows, definitions, group_slot):
    """Check every block, even those skipped by all observed invocations."""
    local = set()
    visited = set()
    for key, op, args in rows:
        if op == "OpVariable" and args[1:] == ["Function"]:
            local.add(key)
            continue
        if op == "OpLabel":
            visited.add(key)
            continue
        if op == "OpSelectionMerge":
            continue
        if op in ("OpBranch", "OpBranchConditional") and visited.intersection(args):
            raise IndirectOutput("Backward branch in mesh conversion")
        if op == "OpLoad" and args[1] != group_slot and args[1] not in local:
            raise IndirectOutput("Nonlocal mesh conversion load")
        if op == "OpStore" and args[0] not in local:
            raise IndirectOutput("Nonlocal mesh conversion store")
        if op == "OpBitcast" and (
            definitions[args[0]] != _FLOAT
            or definitions[definitions[args[1]][1][0]] != _UINT
        ):
            raise IndirectOutput("Expected a scalar uint-to-float bitcast")
        if op == "OpExtInst" and (
            definitions[args[0]] != _UINT
            or args[2] != "FindUMsb"
            or definitions[args[1]] != ("OpExtInstImport", ['"GLSL.std.450"'])
        ):
            raise IndirectOutput("Unknown mesh conversion instruction")
        if op not in _BINARY and op not in (
            "OpLoad",
            "OpStore",
            "OpExtInst",
            "OpBranch",
            "OpBranchConditional",
            "OpBitcast",
            "OpReturnValue",
            "OpLogicalNot",
        ):
            raise IndirectOutput("Unknown mesh conversion operation")


def instructions(body):
    rows = []
    for line in body.splitlines():
        words = line.split()
        if words:
            key = words[0] if words[0].startswith("%") else None
            op, *args = words[2:] if key else words
            rows.append((key, op, args))
    return rows


def check(body, definitions, *, local=False, inputs=(0, 1)):
    """Check every possible uint argument of the conversion.

    The original three-lane mesh is degenerate. Its image cannot by itself
    prove conversion accuracy, so require exact values for all three lanes.
    """
    rows = instructions(body)
    param, op, args = rows.pop(0)
    if op != "OpFunctionParameter":
        raise IndirectOutput("Expected one mesh conversion parameter")
    kind, pointer = definitions[args[0]]
    if (
        kind != "OpTypePointer"
        or pointer[0] != "Function"
        or definitions[pointer[1]] != _UINT
    ):
        raise IndirectOutput("Expected one uint mesh conversion parameter")
    try:
        _check_body(rows, definitions, param)
        arguments = range(3) if local else inputs
        for group in arguments:
            result = _run(rows, definitions, param, group)
            if local and result != group:
                raise IndirectOutput("Incorrect mesh invocation conversion")
    except (ValueError, TypeError, struct.error, KeyError) as error:
        raise IndirectOutput("Unknown mesh conversion operand") from error
