"""Metal pointers that are null for a while, in targets without pointers."""

import shutil

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, link_workgroup_tile
from tests.test_translator.test_memory_pointers import _run, _vulkan_runtime
from tools.coverage import execution

_IN = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
_KERNEL = """#include <metal_stdlib>
using namespace metal;
kernel void run(const device float* in [[buffer(0)]], device float* out [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {{
{body}
}}
"""

# Name -> (body, the first three values the kernel writes).
KERNELS = {
    "set where it is used": (
        """const device float* p = nullptr;
  if (i > 0) { p = in + 1; }
  float r = 7;
  if (i > 0) { r = p[i]; }
  out[i] = r;""",
        [7.0, 3.0, 4.0],
    ),
    "tested": (
        """const device float* p = nullptr;
  if (i > 0) { p = in + 1; }
  out[i] = p != nullptr ? p[i] : 7.0f;""",
        [7.0, 3.0, 4.0],
    ),
    "written through": (
        """device float* p = nullptr;
  p = out + i; *p = in[i]; p = nullptr;
  if (!p) { p = out + i; }
  *p += 1;""",
        [2.0, 3.0, 4.0],
    ),
    "chosen": (
        "const device float* p = (i & 1) ? in + 2 : nullptr; out[i] = p ? *p : 1.0f;",
        [1.0, 3.0, 1.0],
    ),
    "in workgroup memory": (
        """threadgroup float t[2]; threadgroup float* q = nullptr;
  q = t + 1; q[0] = in[i]; out[i] = t[1];""",
        [1.0, 2.0, 3.0],
    ),
    "made null": (
        """const device float* p = in + 2; out[i] = *p;
  if (i > 0) { p = nullptr; }
  if (p == nullptr) { out[i] += 10; }""",
        [3.0, 13.0, 13.0],
    ),
    "conditions of loops": (
        """const device float* p = in + 1; uint n = 0; float sum = 0;
  do { sum += p[n]; n++; if (n == 2) { p = nullptr; } } while (p);
  for (const device float* q = in; q; n++) { if (n > 3 + i) { q = nullptr; } else { sum += q[n]; } }
  out[i] = sum;""",
        [12.0, 17.0, 23.0],
    ),
}


def _translate(tmp_path, body, target):
    path = tmp_path / "kernel.metal"
    path.write_text(_KERNEL.format(body=body))
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
@pytest.mark.parametrize("name", KERNELS)
def test_no_target_writes_the_null_pointer(tmp_path, name, target):
    code = _translate(tmp_path, KERNELS[name][0], target)
    assert "nullptr" not in code and "float*" not in code.replace(" *", "*")


@pytest.mark.parametrize("name", KERNELS)
def test_null_pointers_compute_what_the_source_does(tmp_path, name):
    tools = ("spirv-as", "dxc", "glslangValidator")
    env = _vulkan_runtime() if all(map(shutil.which, tools)) else None
    if env is None:
        pytest.skip(
            "needs lavapipe and vkrun (CROSSTL_CONFORMANCE_VKRUN), DXC and Tint"
        )
    body, expected = KERNELS[name]
    results = {}
    for target, compiled in (
        ("vulkan", None),
        ("directx", "hlsl"),
        ("opengl", "glsl"),
        ("wgsl", "wgsl"),
        ("slang", "slang"),
    ):
        code = _translate(tmp_path, body, target)
        assembly = execution.as_spirv(compiled, code) if compiled else code
        if target == "wgsl" and "OpTypePointer Workgroup" in assembly:
            assembly = link_workgroup_tile(tmp_path, assembly)
        buffers = [("f", _IN), ("f", [0.0] * 9)]
        _read, written = _run(tmp_path, env, assembly, buffers, groups=3)
        results[target] = written[:3]
    assert results == dict.fromkeys(results, expected)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_choice_of_numbers_read_from_a_buffer_is_not_one_of_pointers(
    tmp_path, target
):
    source = """__kernel void run(__global const float* in, __global float* out) {
    uint i = get_global_id(0);
    out[i] = i > 1u ? 5.0f + in[i] : i > 0u ? in[i] - 0.5f : 1.0f;
}
"""
    buffers = [("f", [10.0, 20.0, 30.0, 40.0]), ("f", [0.0] * 4)]
    _read, written = kernel_values(tmp_path, source, target, buffers, 4, suffix=".cl")
    assert written == [1.0, 19.5, 35.0, 45.0]


_CHAINED = """#include <metal_stdlib>
using namespace metal;
kernel void run(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                device const float* c [[buffer(2)]], device const float* rest [[buffer(3)]],
                device float* out [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    float sum = 0;
    for (int i = 0; i < 4; i += 2) {
        if (i + 2 > 3) {
            a = rest;
            b = a + 2;
            c = b + 2;
        }
        for (int j = 0; j < 2; j++) { sum = sum * 10 + a[j] * 100 + b[j] * 10 + c[j]; }
    }
    out[id] = sum;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_buffer_reaches_a_pointer_through_others(tmp_path, target):
    """llama.cpp's attention reads the last block of its keys, values and mask from one buffer."""
    buffers = [("f", values) for values in ([1, 2], [3, 4], [5, 6], range(7, 13), [0])]
    values = kernel_values(tmp_path, _CHAINED, target, buffers, 1)
    # 135 and 246 of the three buffers, then 801 and 912 of the last one: 7, 9, 11 and 8, 10, 12.
    assert values[4] == [((135 * 10 + 246) * 10 + 801) * 10 + 912]
