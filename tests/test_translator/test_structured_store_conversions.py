"""Values stored in members of structured buffers that GLSL, SPIR-V and WGSL output holds as 32-bit words.

The word of a ``float`` member that takes an ``int`` value has the bits of the converted value, not those of the
``int``.
"""

import re
import shutil
import subprocess

import numpy as np
import pytest

import crosstl
from tests.conformance.runtimes import provision
from tests.kernel_value_helpers import vulkan_environment

COUNT = 8
SOURCE = """
struct M { uint a; float3 v; float f; float3x3 m; uint b; int n; int t; float s; };
RWStructuredBuffer<M> p : register(u0);
void helper(RWStructuredBuffer<M> q, uint i, int k) { q[i].v.x = k; }
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    int k = int(i) - 3;
    float g = k * 2.25;
    p[i].f = 5;
    p[i].v.y = p[i].a;
    p[i].v.z = k;
    p[i].m[1][2] = k;
    p[i].b = g + 100;
    p[i].n = g;
    p[i].t *= g;
    p[i].s = i > 2;
    p[i].s += k;
    helper(p, i, k);
}
"""
RECORD = np.dtype(
    [("a", "<u4"), ("v", "<f4", 3), ("f", "<f4"), ("m", "<f4", (3, 3))]
    + [("b", "<u4"), ("n", "<i4"), ("t", "<i4"), ("s", "<f4")]
)


def _translate(tmp_path, backend, **options):
    path = tmp_path / "kernel.hlsl"
    path.write_text(SOURCE)
    return crosstl.translate(str(path), backend=backend, **options)


def _tool(name):
    if shutil.which(name) is None:
        pytest.skip(f"{name} is not on PATH")
    return name


@pytest.mark.parametrize("backend", ["opengl", "vulkan"])
def test_values_are_converted_before_they_are_stored(tmp_path, backend):
    binary = tmp_path / "out.spv"
    if backend == "opengl":
        text = tmp_path / "out.comp"
        command = [_tool("glslangValidator"), "-V", "--target-env", "vulkan1.1"]
    else:
        text = tmp_path / "out.spvasm"
        command = [_tool("spirv-as"), "--target-env", "vulkan1.1"]
    text.write_text(_translate(tmp_path, backend, format_output=backend == "vulkan"))
    built = subprocess.run(
        [*command, str(text), "-o", str(binary)], capture_output=True, text=True
    )
    assert built.returncode == 0, built.stdout + built.stderr
    provisioned = provision("vulkan-lavapipe")
    runner = dict(provisioned.env or {}).get("CROSSTL_CONFORMANCE_VKRUN")
    if not provisioned.available or provisioned.mode != "host" or not runner:
        pytest.skip("no host Vulkan runtime with vkrun")
    records = np.zeros(COUNT, RECORD)
    records["a"], records["t"] = np.arange(COUNT) + 7, 4
    data = tmp_path / "records.bin"
    data.write_bytes(records.tobytes())
    ran = subprocess.run(
        [runner, str(binary), "main", str(COUNT), "1", "1", f"0:inout:{data}"],
        capture_output=True,
        text=True,
        timeout=120,
        env=vulkan_environment(dict(provisioned.env)),
    )
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    index = np.arange(COUNT)
    k = index - 3
    g = k * 2.25
    expected = records.copy()
    expected["f"] = 5
    expected["v"] = np.stack([k, records["a"], k], axis=1)
    expected["m"][:, 2, 1] = k
    expected["b"], expected["n"], expected["t"] = np.trunc(g + 100), np.trunc(g), 4 * g
    expected["s"] = (index > 2) + k
    found = np.frombuffer(data.read_bytes(), RECORD)
    for name in RECORD.names:
        np.testing.assert_array_equal(found[name], expected[name], err_msg=name)


def test_wgsl_converts_the_value(tmp_path):
    code = _translate(tmp_path, "wgsl", format_output=False)
    assert len(re.findall(r"= bitcast<u32>\(f32\(", code)) >= 5, code
    assert "= bitcast<u32>(i32(g))" in code, code


def test_values_of_the_member_type_are_stored_as_they_are(tmp_path):
    path = tmp_path / "kernel.hlsl"
    path.write_text(
        SOURCE.replace("p[i].f = 5;", "p[i].f = g; p[i].n = k; p[i].n = i;")
    )
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert "= floatBitsToUint(g);" in code and "= uint(k);" in code, code
    assert "= uint(int(i))" not in code, code
