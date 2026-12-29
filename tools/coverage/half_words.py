"""Reference words for HLSL and Slang two-lane binary16 probes."""

from __future__ import annotations

from .model import DIRECTIONS, Param, Signature, Type

_GROUPS = {"hlsl": "intrinsics", "slang": "hlsl"}
_FLOAT = ("OpTypeFloat", ["32"])
_UINT = ("OpTypeInt", ["32", "0"])
_HALF = ("OpTypeFloat", ["16"])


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


def rule(result):
    """The conversion or direct Slang arithmetic rule for this probe, if any."""
    if accepts(result):
        return "binary16 conversion in the low 16 bits"
    feature = result.feature
    if (
        result.direction not in DIRECTIONS
        or result.reference
        or result.into
        or feature.language != "slang"
        or feature.category != "function"
        or feature.group != "hlsl"
        or feature.stage != "compute"
        or feature.spelling
    ):
        return ""
    pair = Type("half", (2,))
    params = (Param(pair), Param(pair))
    if feature.name == "copysign_half" and feature.signature == Signature(pair, params):
        return "binary16 magnitude and sign"
    if feature.name == "dot2add" and feature.signature == Signature(
        Type("float"), (*params, Param(Type("float")))
    ):
        return "binary16 dot and binary32 accumulator"
    return ""


def _arithmetic_path(defined, output, dot):
    """Follow the two half2 arguments into Slang's half result and its widening."""
    narrowed, pairs, results, widened = set(), set(), set(), set()
    for ident, (op, args) in defined.items():
        if op == "OpFConvert" and len(args) == 2:
            _, source = defined.get(args[1], ("", []))
            if (
                defined.get(args[0]) == _HALF
                and source
                and defined.get(source[0]) == _FLOAT
            ):
                narrowed.add(ident)
            elif args[0] == output and args[1] in results:
                widened.add(ident)
        elif (
            op == "OpCompositeConstruct"
            and len(args) == 3
            and vector2(defined, args[0], _HALF)
            and args[1] in narrowed
            and args[2] in narrowed
        ):
            pairs.add(ident)
        elif dot and op == "OpFAdd" and len(args) == 3 and args[0] == output:
            if args[1] in widened or args[2] in widened:
                return True
        elif len(args) >= 3 and args[-2] in pairs and args[-1] in pairs:
            if dot:
                if op == "OpDot" and len(args) == 3 and defined.get(args[0]) == _HALF:
                    results.add(ident)
            elif (
                op == "OpFunctionCall"
                and len(args) == 4
                and vector2(defined, args[0], _HALF)
            ):
                results.add(ident)
    return not dot and bool(widened)


def _arithmetic(feature, defined, buffers, data, threads, span):
    import numpy as np

    dot = feature.name == "dot2add"
    if (
        len(data) != 1
        or data[0].shape != (threads + span,)
        or data[0].dtype != np.float32
        or len(buffers) != 2
        or defined[buffers[0]] != _FLOAT
        or (dot and defined[buffers[1]] != _FLOAT)
        or (not dot and not vector2(defined, buffers[1], _FLOAT))
        or not _arithmetic_path(defined, buffers[1], dot)
    ):
        return None
    values = data[0][: threads + (4 if dot else 3)]
    if not np.all(np.abs(values) <= 4):
        return None
    if dot:
        # Unlike DXC, Slang emits a half OpDot. Only the last add is float.
        half = values[:-1].astype(np.float16)
        products = half[:-2] * half[2:]
        sums = products[:-1] + products[1:]
        return (sums.astype(np.float32) + values[4:]).view(np.uint32)

    # Exercise both signs of zero as magnitudes and as sign sources.
    values[:8] = (0.0, -0.0, -1.0, 1.0, 0.0, -0.0, 2.0, -2.0)
    half = values.astype(np.float16)
    expected = np.copysign(half[:-2], half[2:]).astype(np.float32)
    return np.column_stack((expected[:-1], expected[1:])).ravel().view(np.uint32)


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

    if feature.name in ("copysign_half", "dot2add"):
        return _arithmetic(feature, defined, buffers, data, threads, span)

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
