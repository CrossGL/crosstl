"""Explicit interpolation of one smooth fragment input across a 4×4 viewport.

A multisample reader preserves all four samples. The centroid fixture covers
only one sample on each edge. It leaves every other sample untouched.
"""

from __future__ import annotations

from .model import Feature, Param, Signature, Type

LABEL = "interpolation"
_SAMPLE_IDS = ((0,), (1,), (2,), (3,))

# DXC at -O0 passes a temporary instead of the Input variable to GLSL.std.450.
# A Vulkan comparison of that invalid SPIR-V is not a native HLSL reference.
_OPERATIONS = {
    ("glsl", "interpolateAtCentroid"): "InterpolateAtCentroid",
    ("glsl", "interpolateAtSample"): "InterpolateAtSample",
    ("glsl", "interpolateAtOffset"): "InterpolateAtOffset",
    ("slang", "EvaluateAttributeAtCentroid"): "InterpolateAtCentroid",
    ("slang", "EvaluateAttributeAtSample"): "InterpolateAtSample",
    ("slang", "EvaluateAttributeSnapped"): "InterpolateAtOffset",
}
_OPERATIONS.update(
    {("gles", name): op for (lang, name), op in _OPERATIONS.items() if lang == "glsl"}
)
_OPERATIONS.update({("spirv", op): op for op in set(_OPERATIONS.values())})
NAMES = frozenset(name for _, name in _OPERATIONS)
CENTROIDS = frozenset(
    name for (_, name), op in _OPERATIONS.items() if op == "InterpolateAtCentroid"
)


class UnsafePosition(ValueError):
    """A dynamic or out-of-range operand cannot be sampled deliberately."""


_TARGETS = {(lang, op): name for (lang, name), op in _OPERATIONS.items()}


def opcode(language: str, name: str) -> str:
    return _OPERATIONS.get((language, name), "")


def counterpart(language: str, name: str, target: str) -> str:
    op = opcode(language, name)
    # Slang's signed sixteenths and GLSL's floating pixel offset are distinct
    # semantic keys in the matrix.
    if (
        op == "InterpolateAtOffset"
        and "slang" in (language, target)
        and language != target
    ):
        return ""
    return _TARGETS.get((target, op), "")


def scalar(language: str, name: str) -> bool:
    return language != "slang" or name == "EvaluateAttributeSnapped"


def supports(feature: Feature) -> bool:
    language, name = feature.language, feature.name
    op = opcode(language, name)
    if not op:
        return False
    kind = Type("float", () if scalar(language, name) else (2,))
    slang = language == "slang"
    params = [Param(kind)]
    if op == "InterpolateAtOffset":
        params.append(Param(Type("int" if slang else "float", (2,))))
    elif op == "InterpolateAtSample":
        params.append(Param(Type("uint" if slang else "int")))
    crossgl = name if slang and op != "InterpolateAtCentroid" else _TARGETS["glsl", op]
    return (
        feature.category == "function"
        and feature.stage == "fragment"
        and feature.crossgl == crossgl
        and feature.signature == Signature(kind, tuple(params))
        and not feature.target
        and not feature.spelling
        and not feature.extension
        and not feature.counterpart
    )


def source(feature: Feature, *, crossgl=False) -> str:
    if not supports(feature):
        raise ValueError("not a supported fragment interpolant")
    language, name = feature.language, feature.name
    op = opcode(language, name)
    single = scalar(language, name)
    slang = language == "slang"
    uv = "input.uv" if crossgl else "uv"
    operation = feature.crossgl if crossgl or not slang else name
    kind = "float" if single else "vec2" if crossgl else "float2"
    if op == "InterpolateAtCentroid":
        color = f"{operation}({uv}), " + ("0.5, " if single else "") + "0.0, 1.0"
    else:
        if op == "InterpolateAtSample":
            offsets = ("1u", "2u") if slang else ("1", "2")
        elif slang:
            vector = "ivec2" if crossgl else "int2"
            offsets = (f"{vector}(4, -6)", f"{vector}(-4, 4)")
        else:
            offsets = ("vec2(0.25, -0.375)", "vec2(-0.25, 0.25)")
        color = ", ".join(f"{operation}({uv}, {offset})" for offset in offsets)
        if single:
            color += ", 0.5, 1.0"
    if crossgl:
        return f"""shader Probe {{
    struct FragmentInput {{ {kind} uv; }}
    struct FragmentOutput {{ vec4 color; }}
    fragment {{
        FragmentOutput main(FragmentInput input) {{
            FragmentOutput output;
            output.color = vec4({color});
            return output;
        }}
    }}
}}
"""
    if slang:
        return f"""[shader("fragment")]
float4 main({kind} uv : TEXCOORD0) : SV_Target {{
    return float4({color});
}}
"""
    profile = (
        "#version 320 es\nprecision highp float;\nprecision highp int;"
        if language == "gles"
        else "#version 460"
    )
    return f"""{profile}
layout(location = 0) in float uv;
layout(location = 0) out vec4 color;
void main() {{
    color = vec4({color});
}}
"""


def pixels(language, name, samples, clear):
    """Reference positions in pixel space, in sample-major attachment order."""
    op = opcode(language, name)
    single = scalar(language, name)
    for sample, location in enumerate(samples):
        for y in range(4):
            for x in range(4):
                if op == "InterpolateAtCentroid":
                    if (x, sample) not in ((0, 2), (3, 1)):
                        yield from clear
                        continue
                    positions = (location,)
                elif op == "InterpolateAtSample":
                    positions = (samples[1], samples[2])
                else:
                    positions = ((0.75, 0.125), (0.25, 0.75))
                for dx, dy in positions:
                    u, v = (x + dx) / 4, (y + dy) / 4
                    if single:
                        yield u + 4 * v
                    else:
                        yield from (u, v)
                if op == "InterpolateAtCentroid":
                    if single:
                        yield 0.5
                    yield from (0, 1)
                elif single:
                    yield from (0.5, 1)


def _positions(definitions):
    """Recognize only exact constants used in the checked SPIR-V profiles.

    Slang expresses an offset as a signed integer vector divided by 16.
    Never dispatch an out-of-range, dynamic or unrecognized sample or offset.
    """
    values = {}
    ints = (("OpTypeInt", ["32", "0"]), ("OpTypeInt", ["32", "1"]))
    for key, (op, args) in definitions.items():
        if op == "OpConstant" and len(args) == 2:
            try:
                value = float(args[1])
            except ValueError:
                continue
            if -8 <= value <= 16 and (16 * value).is_integer():
                values[key] = (value,)
        elif op in ("OpConstantComposite", "OpCompositeConstruct") and len(args) == 3:
            left = values.get(args[1], ())
            right = values.get(args[2], ())
            if len(left) == len(right) == 1:
                values[key] = left + right
        elif op in ("OpFNegate", "OpConvertSToF") and args[1] in values:
            value = values[args[1]]
            values[key] = tuple(-v for v in value) if op == "OpFNegate" else value
        elif op == "OpBitcast" and args[1] in values:
            # Slang's unsigned sample becomes a signed integer in SPIR-V.
            # Only a literal sample in range has the same value in both.
            constant, src = definitions[args[1]]
            if (
                constant == "OpConstant"
                and definitions[src[0]] in ints
                and definitions[args[0]] in ints
                and values[args[1]] in _SAMPLE_IDS
            ):
                values[key] = values[args[1]]
        elif op == "OpFDiv" and values.get(args[2]) == (16, 16) and args[1] in values:
            values[key] = tuple(v / 16 for v in values[args[1]])
    return values


def check_positions(definitions, expected):
    """Return whether the requested operation survived, refusing unsafe arguments."""
    points = _positions(definitions)
    operations = []
    for op, args in definitions.values():
        if (
            op != "OpExtInst"
            or len(args) < 4
            or not args[2].startswith("InterpolateAt")
        ):
            continue
        operation = args[2]
        operations.append(operation)
        if operation == "InterpolateAtCentroid":
            continue
        pos = points.get(args[-1], ())
        if operation == "InterpolateAtSample":
            if pos not in _SAMPLE_IDS:
                raise UnsafePosition(
                    "expected a constant sample index from zero to three"
                )
        elif (
            operation != "InterpolateAtOffset"
            or len(pos) != 2
            or not all(-0.5 <= v <= 0.4375 and (16 * v).is_integer() for v in pos)
        ):
            raise UnsafePosition("expected two constant four-bit interpolation offsets")
    return operations == [expected] * (1 if expected == "InterpolateAtCentroid" else 2)
