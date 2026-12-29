"""Reference words for HLSL and Slang's two-lane f16tof32 and f32tof16 probes."""

from __future__ import annotations

from .model import Param, Signature, Type

_GROUPS = {"hlsl": "intrinsics", "slang": "hlsl"}
_FLOAT = ("OpTypeFloat", ["32"])
_UINT = ("OpTypeInt", ["32", "0"])


def accepts(result):
    """Only direct references with a word boundary between half and float."""
    feature = result.feature
    return (
        not result.reference
        and feature.language in _GROUPS
        and feature.name in ("f16tof32", "f32tof16")
        and feature.category == "function"
        and feature.stage == "compute"
        and feature.group == _GROUPS[feature.language]
        and not feature.spelling
    )


def vector2(defined, ident, scalar):
    """Whether this SPIR-V type is a pair of the requested scalar."""
    op, args = defined.get(ident, ("", []))
    return op == "OpTypeVector" and args[1:] == ["2"] and defined.get(args[0]) == scalar


def _dxc(defined, unpack):
    # DXC processes each component separately with the GLSL extended instructions.
    opcode = "UnpackHalf2x16" if unpack else "PackHalf2x16"
    return (
        sum(
            op == "OpExtInst"
            and len(args) == 4
            and args[2] == opcode
            and defined.get(args[1]) == ("OpExtInstImport", ['"GLSL.std.450"'])
            and (
                vector2(defined, args[0], _FLOAT)
                if unpack
                else defined.get(args[0]) == _UINT
            )
            for op, args in defined.values()
        )
        == 2
    )


def _slang(defined, output, unpack):
    # A float-to-half conversion widened back to float can disappear on
    # lavapipe. Require an actual bitcast through the unsigned word pair.
    half = ("OpFConvert", ("OpTypeFloat", ["16"]))
    short = ("OpUConvert", ("OpTypeInt", ["16", "0"]))
    (narrow, before), (widen, after) = (short, half) if unpack else (half, short)
    narrowed, converted = set(), set()
    for ident, (op, args) in defined.items():
        if len(args) != 2:
            continue
        target, source = args
        if op == narrow and vector2(defined, target, before):
            narrowed.add(ident)
        elif (
            op == "OpBitcast" and source in narrowed and vector2(defined, target, after)
        ):
            converted.add(ident)
        elif op == widen and target == output and source in converted:
            return True
    return False


def prepare(feature, defined, buffers, data, threads, span):
    """Seed both shaders only after validating the reference. Return the active words."""
    import numpy as np

    unpack = feature.name == "f16tof32"
    src, dst = ("uint", "float") if unpack else ("float", "uint")
    if (
        feature.signature != Signature(Type(dst, (2,)), (Param(Type(src, (2,))),))
        or len(data) != 1
        or data[0].shape != (threads + span,)
        or data[0].dtype != (np.uint32 if unpack else np.float32)
        or len(buffers) != 2
        or defined[buffers[0]] != (_UINT if unpack else _FLOAT)
        or not vector2(defined, buffers[1], _FLOAT if unpack else _UINT)
    ):
        return None
    if feature.language == "hlsl":
        if not _dxc(defined, unpack):
            return None
    elif not _slang(defined, buffers[1], unpack):
        return None

    # Both zero signs, the normal limits and representable values around one.
    patterns = np.array(
        [
            0x0000,
            0x8000,
            0x0400,
            0x8400,
            0x7BFF,
            0xFBFF,
            0x3BFF,
            0xBBFF,
            0x3C00,
            0xBC00,
            0x3C01,
            0xBC01,
        ],
        np.uint16,
    )
    values = data[0][: threads + 1]
    if unpack:
        # Retain the existing small low words. A distinct nonzero upper
        # half in each input catches selecting the wrong half or lane.
        if np.any(values > 15):
            return None
        values[: len(patterns)] = patterns
        values |= (np.arange(len(values), dtype=np.uint32) + 0x4000) << 16
        halves = values.astype(np.uint16).view(np.float16)
        expected = halves.astype(np.float32).view(np.uint32)
    else:
        if not np.all(np.abs(values) <= 4):
            return None
        # Around both an even and an odd mantissa, include the midpoint
        # and the nearest float on either side of the half rounding boundary.
        ties = np.array([1 + 2**-11, 1 + 3 * 2**-11], np.float32)
        ties = np.concatenate((ties, -ties))
        seeds = np.concatenate(
            (
                patterns.view(np.float16).astype(np.float32),
                np.nextafter(ties, np.float32(-np.inf)),
                ties,
                np.nextafter(ties, np.float32(np.inf)),
            )
        )
        values[: len(seeds)] = seeds
        expected = values.astype(np.float16).view(np.uint16).astype(np.uint32)
    # Invocation i reads element i and i + 1, then writes one pair.
    return np.column_stack((expected[:-1], expected[1:])).ravel()
