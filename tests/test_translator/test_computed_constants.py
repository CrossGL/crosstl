"""``const`` variables with a computed value, in GLSL versions that accept ``const`` on constant expressions only."""

import re
import shutil
import subprocess

import pytest

import crosstl

HLSL = """float4 main(float3 n : NORMAL) : SV_Target {
  const float3 unit = normalize(n);
  const float size = 3;
  const float twice = size * 2;
  const float weights[2] = { n.x, twice };
  for (int i = 0; i < 2; ++i) { const float w = weights[i]; if (w > size) return float4(unit * w, twice); }
  return float4(unit, twice);
}
"""
METAL = """#include <metal_stdlib>
using namespace metal;
struct V { float4 at [[position]]; float3 n; };
float half_of(float size) { const float result = size / 2; return result; }
fragment float4 shade(V in [[stage_in]]) {
  const float size = 3;
  const auto unit = normalize(in.n);
  const float parts[2] = { unit.x, unit.y };
  float sum = 0;
  for (const float part : parts) { sum += part; }
  return float4(unit * half_of(sum), size);
}
"""
SOURCES = {".hlsl": HLSL, ".metal": METAL}
TARGETS = {"opengl": 420, "gles": None, "webgl": None}


def _translate(tmp_path, suffix, source, target):
    path = tmp_path / f"source{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("suffix", SOURCES)
def test_only_constant_expressions_stay_const(tmp_path, suffix, target):
    code = _translate(tmp_path, suffix, SOURCES[suffix], target)
    version = int(re.match(r"(?://.*\n)*#version (\d+)", code)[1])
    assert TARGETS[target] is None or version < TARGETS[target]
    assert set(re.findall(r"\bconst \w+ (\w+)", code)) <= {"size", "twice"}
    assert re.search(r"\bconst float size = 3", code)
    if not shutil.which("glslangValidator"):
        pytest.skip("glslangValidator is not installed")
    shader = tmp_path / "shader.frag"
    shader.write_text(code)
    checked = subprocess.run(
        ["glslangValidator", str(shader)], capture_output=True, text=True, check=False
    )
    assert checked.returncode == 0, checked.stdout


def test_later_versions_keep_computed_constants(tmp_path):
    source = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void run(device float* a [[buffer(0)]]) { const float x = a[0]; a[1] = x; }\n"
    )
    code = _translate(tmp_path, ".metal", source, "opengl")
    assert "#version 430" in code
    assert re.search(r"\bconst float x = ", code)
