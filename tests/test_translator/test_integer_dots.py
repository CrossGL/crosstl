"""``dot`` of integer vectors adds the products as integers in every output.

SPIR-V and Rust output refused it, Mojo output called its ``Float32`` helper, and WGSL output computed it in ``f32``,
which gives 900060096 instead of 900060063 for the first dot product below.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute
from tools.coverage import validators

SOURCE = """
RWStructuredBuffer<int> values : register(u0);
RWStructuredBuffer<int> r : register(u1);
uint next(inout uint n) { n++; return n; }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    int3 a = int3(values[id.x], -2, 3);
    uint2 u = uint2(values[id.x], 0x80000001);
    uint n = 0;
    r[0] = dot(int4(a, 7), int4(a, 7));
    r[1] = dot(a, int3(4, 5, 6));
    r[2] = asint(dot(u, uint2(70001, 3)));
    r[3] = asint(dot(a.xy, u));
    r[4] = asint(dot(uint2(next(n), 2), uint2(5, next(n))));
    r[5] = (int)dot(float2(a.xy), float2(1.5, 2.0));
}
"""
X = 30001
RESULT = [X * X + 62, 4 * X + 8, X * 70001 + 3 - 2**31, X * X - 2, 9, 44997]
CHECKS = {
    "opengl": ["glslangValidator", "-S", "comp", "out.opengl"],
    "wgsl": ["naga", "out.wgsl"],
    "vulkan": ["spirv-as", "--target-env", "vulkan1.1", "out.vulkan", "-o", "out.spv"],
    "mojo": ["build", "--emit", "object", "-o", "out.o", "out.mojo"],
}


def translate(tmp_path, target, source=SOURCE):
    path = tmp_path / "probe.hlsl"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    command = CHECKS.get(target)
    if target == "mojo":
        # Another program can have this name: Perl's Mojolicious installs a mojo.
        mojo = validators.command("mojo")
        command = [*mojo, *command] if mojo else None
    if command and shutil.which(command[0]):
        (tmp_path / f"out.{target}").write_text(code, encoding="utf-8")
        done = subprocess.run(
            command, cwd=tmp_path, capture_output=True, text=True, timeout=120
        )
        assert done.returncode == 0, done.stdout + done.stderr + code
    return code


@pytest.mark.parametrize("target", ["wgsl", "rust", "mojo"])
def test_integer_vectors_use_the_integer_helper(tmp_path, target):
    code = translate(tmp_path, target)
    for name in ("i32x4", "i32x3", "u32x2"):
        assert f"cgl_rule_dot_{name}" in code
    # A helper is defined once, and the float dot keeps the target's function.
    if target == "rust":
        assert code.count("fn cgl_rule_dot_u32x2(") == 1
        assert ".dot(" in code
    if target == "wgsl":
        assert "dot(vec2<f32>(a.xy), vec2<f32>(1.5, 2.0))" in code


def test_spirv_computes_the_integer_sums(tmp_path):
    translate(tmp_path, "vulkan")
    if not (tmp_path / "out.spv").exists():
        pytest.skip("spirv-as is not installed")
    binary = tmp_path / "out.spv"
    _, results = run_compute(tmp_path, binary, [("i", [X]), ("i", [0] * 6)])
    assert results == RESULT


@pytest.mark.parametrize(
    "target", ["cuda", "directx", "hip", "metal", "opengl", "slang"]
)
def test_other_targets_keep_their_own_form(tmp_path, target):
    assert "cgl_rule_dot_" not in translate(tmp_path, target)


def test_a_program_function_named_dot_is_called(tmp_path):
    source = """
    RWStructuredBuffer<int> r : register(u0);
    int dot(int2 a, int2 b) { return a.x - b.y; }
    [numthreads(1, 1, 1)]
    void main(uint3 id : SV_DispatchThreadID) { r[0] = dot(int2(r[1], 2), int2(3, 4)); }
    """
    assert "cgl_rule_dot_" not in translate(tmp_path, "rust", source)
