"""Descriptor-free companions for derivative rows and translation pairs.

The usual compiler probe reads uniform data and stores through outp[0].
Drawing it would race and the derivative would always be zero. Keep it for
compiler and IR checks. Draw the same unary overload on a varying instead.
"""

from __future__ import annotations

import re

from . import rustgpu
from .model import Feature, Param, Signature, Type

LABEL = "derivative"
_WIDTHS = {
    "glsl": 3,
    "gles": 3,
    "spirv": 3,
    "wgsl": 3,
    "hlsl": 2,
    "slang": 2,
    "rust": 1,
}


def _spellings():
    names = {}
    for axis, dx, wgsl, op in (
        ("dFdx", "ddx", "dpdx", "OpDPdx"),
        ("dFdy", "ddy", "dpdy", "OpDPdy"),
        ("fwidth", "fwidth", "fwidth", "OpFwidth"),
    ):
        for mode in ("", "Coarse", "Fine"):
            suffix = "_" + mode.lower() if mode else ""
            name = axis + mode
            value = name, op + mode
            names["glsl", name] = value
            if not mode:
                names["gles", name] = value
            names["wgsl", wgsl + mode] = value
            names["spirv", op + mode] = value
            names["slang", dx + suffix] = value
            if dx != "fwidth" or not suffix:
                names["hlsl", dx + suffix] = value
            names["rust", "Derivative::" + axis.lower() + suffix] = value
    return names


_NAMES = _spellings()
_OPERATIONS = {(lang, op): name for (lang, name), (_, op) in _NAMES.items()}


def counterpart(language: str, name: str, target: str) -> str:
    """Look up the exact target operation, including the derivative mode."""
    return _OPERATIONS.get((target, opcode(language, name)), "")


def opcode(language: str, name: str) -> str:
    return _NAMES.get((language, name), ("", ""))[1]


def profile(language: str, name: str) -> str:
    op = opcode(language, name)
    if language != "rust" or not op:
        return ""
    if op.endswith(("Coarse", "Fine")):
        return rustgpu.FRAGMENT_DERIVATIVE
    return rustgpu.FRAGMENT_CORE


def supports(feature: Feature, *, draw=False) -> bool:
    language, name = feature.language, feature.name
    expected = _NAMES.get((language, name))
    if not expected or feature.crossgl != expected[0]:
        return False
    spelling = {"rust": "." + name.rpartition("::")[2], "spirv": expected[0]}.get(
        language, ""
    )
    width = _WIDTHS[language]
    kind = Type("float", () if width == 1 else (width,))
    return (
        feature.category == "function"
        and feature.stage == "fragment"
        and feature.spelling == spelling
        and feature.signature == Signature(kind, (Param(kind),))
        and not feature.extension
        and not feature.counterpart
        and feature.target == (profile(language, name) if draw else "")
    )


def source(feature: Feature, *, crossgl=False) -> str:
    """Vary the slope once per aligned 2x2 quad, so all possible coarse pairs agree."""
    if not supports(feature):
        raise ValueError("not a direct fragment derivative")
    language = feature.language
    width = _WIDTHS[language]
    uv = "input.uv" if crossgl else "uv"
    planes = (
        f"8.0 * {uv}.x - 4.0 * {uv}.y",
        f"12.0 * {uv}.y - 4.0 * {uv}.x",
        f"16.0 * {uv}.x - 8.0 * {uv}.y",
    )
    values = ", ".join(planes[:width])
    factor = f"(1.0 + floor({uv}.x * 2.0) + 2.0 * floor({uv}.y * 2.0))"
    fill = {1: f"{uv}.x, {uv}.y, ", 2: f"{uv}.x, ", 3: ""}[width]
    color = f"r, {fill}{uv}.x + 4.0 * {uv}.y"
    if crossgl:
        kind = "float" if width == 1 else f"vec{width}"
        value = f"({values})" if width == 1 else f"{kind}({values})"
        return f"""shader Probe {{
    struct FragmentInput {{ vec2 uv; }}
    struct FragmentOutput {{ vec4 color; }}
    fragment {{
        FragmentOutput main(FragmentInput input) {{
            FragmentOutput output;
            {kind} a = {value} * {factor};
            {kind} r = {feature.crossgl}(a);
            output.color = vec4({color});
            return output;
        }}
    }}
}}
"""
    if language in ("glsl", "gles", "spirv"):
        profile = (
            "#version 320 es\nprecision highp float;\nprecision highp int;"
            if language == "gles"
            else "#version 460"
        )
        return f"""{profile}
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() {{
    vec3 a = vec3({values}) * {factor};
    vec3 r = {feature.crossgl}(a);
    color = vec4({color});
}}
"""
    if language in ("hlsl", "slang"):
        attribute = '[shader("fragment")]\n' if language == "slang" else ""
        return f"""{attribute}float4 main(float2 uv : TEXCOORD0) : SV_Target {{
    float2 a = float2({values}) * {factor};
    float2 r = {feature.name}(a);
    return float4({color});
}}
"""
    if language == "wgsl":
        return f"""@fragment
fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {{
    let a = vec3<f32>({values}) * {factor};
    let r = {feature.name}(a);
    return vec4<f32>({color});
}}
"""
    method = feature.name.split("::")[1]
    return f"""#![no_std]
use spirv_std::arch::*;
use spirv_std::glam::*;
use spirv_std::num_traits::Float;
use spirv_std::spirv;
#[spirv(fragment)]
pub fn main(uv: Vec2, color: &mut Vec4) {{
    let a: f32 = ({values}) * (1.0 + (uv.x * 2.0).floor() + 2.0 * (uv.y * 2.0).floor());
    let r: f32 = a.{method}();
    *color = Vec4::new({color});
}}
"""


class UnverifiedQuad(ValueError):
    """The helper probe could call a derivative on a nonuniform path."""


def _query_path(assembly, entry):
    """DXC can wrap the query, and Slang wraps each derivative in a function."""
    # Each additional function must be called once, directly by the entry.
    # The uniform-flow check below covers both the entry and those callees.
    functions = dict(
        re.findall(
            r"^\s*(%\d+) = OpFunction (.*?)^\s*OpFunctionEnd", assembly, re.M | re.S
        )
    )
    call = r"= OpFunctionCall %\d+ (%\d+)"
    targets = re.findall(call, functions.get(entry, ""))
    if (
        entry not in functions
        or len(targets) > 2
        or sorted(targets) != sorted(functions.keys() - {entry})
        or targets != re.findall(call, assembly)
    ):
        raise UnverifiedQuad("Unverified helper-invocation call graph")
    # In these modules each branch can store a flag in a function-local
    # variable. Ignore only those stores when proving reconvergence.
    local_variables = set(
        re.findall(r"^\s*(%\d+) = OpVariable %\d+ Function\b", assembly, re.M)
    )
    return re.sub(
        r"^\s*OpStore (%\d+) %\d+$",
        lambda m: "" if m[1] in local_variables else m[0],
        assembly,
        flags=re.M,
    )


def helper_reads(assembly, entry, helper, *, companion: bool) -> bool:
    """Prove unconditional helper reads and derivative execution."""
    query = helper is None
    if query:
        assembly = _query_path(assembly, entry)
    # rust-gpu materializes the flag with two empty branches and an OpPhi.
    # Both arms rejoin before either derivative. Any other branch, early
    # termination or demotion needs a separate quad-uniformity proof.
    linear = re.sub(
        r"OpSelectionMerge (%\d+) None\s+OpBranchConditional %\d+ (%\d+) (%\d+)"
        r"\s+\2 = OpLabel\s+OpBranch \1\s+\3 = OpLabel\s+OpBranch \1\s+\1 = OpLabel",
        "",
        assembly,
    )
    if re.search(
        r"^\s*Op(?:Branch|Switch|Kill|TerminateInvocation|Demote|Unreachable)",
        linear,
        re.M,
    ):
        raise UnverifiedQuad("Unverified helper-invocation control flow")
    body = assembly
    if not query:
        function = re.search(
            rf"^\s*{re.escape(entry)} = OpFunction .*?^\s*OpFunctionEnd",
            assembly,
            re.M | re.S,
        )
        if not function or not re.search(
            rf"= OpLoad %\w+ {re.escape(helper)}\b", function[0]
        ):
            return False
        body = function[0]
    op = r"= (Op(?:DPd[xy]|Fwidth)\w*) "
    expected = ["OpDPdx", "OpDPdy"] if companion else []
    return sorted(re.findall(op, assembly)) == sorted(re.findall(op, body)) == expected


def keeps_mode(assembly: str, op: str) -> bool:
    # A plane alone cannot tell fine and coarse derivatives apart.
    return not op or set(
        re.findall(
            r"^\s*%\w+ = (Op(?:DPd[xy]|Fwidth)(?:Coarse|Fine)?) ", assembly, re.M
        )
    ) == {op}


def pixels(language: str, name: str):
    """Slopes per pixel, including signs. The last channel identifies every pixel."""
    op = opcode(language, name)
    dx, dy = (2, -1, 4), (-1, 3, -2)
    if op.startswith("OpDPdx"):
        gradient = dx
    elif op.startswith("OpDPdy"):
        gradient = dy
    else:
        gradient = tuple(abs(x) + abs(y) for x, y in zip(dx, dy))
    width = _WIDTHS[language]
    for y in range(4):
        for x in range(4):
            scale = 1 + x // 2 + 2 * (y // 2)
            yield from (value * scale for value in gradient[:width])
            u, v = (x + 0.5) / 4, (y + 0.5) / 4
            yield from (u, v)[: 3 - width]
            yield u + 4 * v
