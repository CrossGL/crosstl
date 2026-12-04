"""Slang ``select`` calls in a source that defines its own ``select`` (#4587).

The import used to copy every ``select`` call unchanged once the source defined a ``select``, so a call to Slang's
built-in ``select(cond, t, f)`` reached CrossGL, which takes the condition last, with its arguments in the wrong
order. The source's ``select`` is now renamed, each call is decided by its argument types, and a call the types do
not settle is refused. Metal output is compiled with the Metal toolchain, HLSL output with DXC and Slang output with
slangc when each is installed.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.slang.slang_select_import import SlangSelectOverloadError

MIXED = """RWStructuredBuffer<float> fin;
RWStructuredBuffer<int> iin;
RWStructuredBuffer<int2> outp;
float select(float first, float second, bool flag) { if (flag) { return first; } return second; }
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    bool2 a0 = bool2((fin[i + 0u] > 0.0), (fin[i + 1u] > 0.0));
    int2 a1 = int2(iin[i + 0u], iin[i + 1u]);
    int2 a2 = int2(iin[i + 2u], iin[i + 3u]);
    int2 r = select(a0, a1, a2);
    r.x += int(select(1.0, 2.0, fin[i] > 0.0));
    outp[i] = r;
}
"""


def translate(tmp_path, source, backend):
    path = tmp_path / "mixed.slang"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend)


def squash(code):
    return re.sub(r"\s+", " ", code)


def run(tmp_path, command):
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_builtin_select_is_written_in_crossgl_order(tmp_path):
    crossgl = squash(translate(tmp_path, MIXED, "cgl"))
    assert "ivec2 r = select(a2, a1, a0);" in crossgl
    assert "float select_1(float first, float second, bool flag)" in crossgl
    assert "r.x += int(select_1(1.0, 2.0, fin[i] > 0.0));" in crossgl
    assert "select(a0" not in crossgl
    assert "float select(" not in crossgl


def test_renamed_select_takes_a_name_the_source_does_not_use(tmp_path):
    source = MIXED.replace(
        "[shader", "int select_1(int value) { return value; }\n[shader", 1
    )
    crossgl = squash(translate(tmp_path, source, "cgl"))
    assert "float select_2(float first, float second, bool flag)" in crossgl
    assert "int select_1(int value)" in crossgl
    assert "ivec2 r = select(a2, a1, a0);" in crossgl


def test_a_call_with_the_source_select_s_parameter_types_calls_it(tmp_path):
    source = MIXED.replace(
        "float select(float first, float second, bool flag)",
        "float select(bool flag, float first, float second)",
    ).replace("select(1.0, 2.0, fin[i] > 0.0)", "select(fin[i] > 0.0, 1.0, 2.0)")
    crossgl = squash(translate(tmp_path, source, "cgl"))
    assert "r.x += int(select_1(fin[i] > 0.0, 1.0, 2.0));" in crossgl
    assert "ivec2 r = select(a2, a1, a0);" in crossgl


def test_metal_output_compiles(tmp_path):
    metal = translate(tmp_path, MIXED, "metal")
    assert "int2 r = select(a2, a1, a0);" in metal
    assert "select_1(1.0, 2.0, " in metal
    if shutil.which("xcrun") is None:
        pytest.skip("the Metal toolchain is not installed")
    (tmp_path / "out.metal").write_text(metal, encoding="utf-8")
    run(
        tmp_path,
        ["xcrun", "-sdk", "macosx", "metal", "-c", "out.metal", "-o", "out.air"],
    )


def test_hlsl_output_compiles(tmp_path):
    hlsl = translate(tmp_path, MIXED, "directx")
    assert "int2 r = select(a0, a1, a2);" in hlsl
    assert "select_1(1.0, 2.0, " in hlsl
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not installed")
    (tmp_path / "out.hlsl").write_text(hlsl, encoding="utf-8")
    run(tmp_path, [dxc, "-T", "cs_6_2", "-E", "CSMain", "out.hlsl", "-Fo", "out.dxil"])


def test_slang_output_compiles(tmp_path):
    slang = translate(tmp_path, MIXED, "slang")
    assert "int2 r = select(a0, a1, a2);" in slang
    assert "select_1(1.0, 2.0, " in slang
    slangc = shutil.which("slangc")
    if slangc is None:
        pytest.skip("slangc is not installed")
    (tmp_path / "out.slang").write_text(slang, encoding="utf-8")
    run(tmp_path, [slangc, "out.slang", "-target", "spirv", "-o", "out.spv"])


@pytest.mark.parametrize(
    "call",
    ["select(fin[i] > 0.0, 1, 2.0)", "select(a1, a1, a2)"],
    ids=["mixed-operands", "integer-condition"],
)
def test_a_select_call_the_types_do_not_settle_is_refused(tmp_path, call):
    source = MIXED.replace("select(1.0, 2.0, fin[i] > 0.0)", call)
    with pytest.raises(SlangSelectOverloadError) as error:
        translate(tmp_path, source, "cgl")
    assert error.value.reason == "select-overload-ownership-unresolved"
    assert error.value.call.startswith("select(")
    assert "select" in str(error.value)
