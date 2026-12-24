"""GLSL output evaluates the run-time initializers of module variables at the start of the entry point."""

import pytest

import crosstl
from tools.coverage import validators

HLSL = """
cbuffer C : register(b1) { float scale; }
static const float2 base = float2(1, 2);
static float2 pair = float2(scale, base.y);
static float twice = pair.x * 2;
static float seed = sin(scale);
float next() { seed += 1; return seed; }
RWStructuredBuffer<float> o : register(u0);
[numthreads(1, 1, 1)] void main() { pair.x += 1; o[0] = pair.x + twice + next(); }
"""
GLSL = """#version 450
layout(local_size_x = 1) in;
layout(binding = 1) uniform C { float scale; };
layout(binding = 0) buffer O { float o[]; };
const vec2 base = vec2(1.0, 2.0);
vec2 pair = vec2(scale, base.y);
float twice = pair.x * 2.0;
float seed = sin(scale);
float next() { seed += 1.0; return seed; }
void main() { pair.x += 1.0; o[0] = pair.x + twice + next(); }
"""


@pytest.mark.parametrize("suffix, text", [("hlsl", HLSL), ("comp", GLSL)])
@pytest.mark.parametrize("target", ["opengl", "gles", "wgsl"])
def test_constant_buffer_members_are_read_in_the_entry_point(
    tmp_path, target, suffix, text
):
    path = tmp_path / f"program.{suffix}"
    path.write_text(text, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    entry = code[code.index("compute_main" if target == "wgsl" else "void main()") :]
    positions = [
        entry.index(step) for step in ("pair = ", "twice = ", "seed = ", "pair.x")
    ]
    assert positions[0] < positions[1] < positions[2]
    if target != "wgsl":
        assert "vec2(scale, base.y)" not in code[: code.index("void main()")]
    language = {"opengl": "glsl"}.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, "compute")
        assert verdict.accepted, verdict.log


def test_constant_initializers_stay_on_the_declaration(tmp_path):
    path = tmp_path / "program.hlsl"
    path.write_text(
        """static float2 pair = float2(1, 2); RWStructuredBuffer<float> o : register(u0);
        [numthreads(1, 1, 1)] void main() { pair.x += 1; o[0] = pair.x + pair.y; }""",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert "vec2 pair = vec2(1, 2);" in code
