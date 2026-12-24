"""Metal locals that hide a pointer parameter of the same name, in HLSL output.

HLSL output keeps the offset of a pointer ``k`` in ``k_offset``. In ``for (short k = 0; k < 4; ++k)`` it took the
counter for the pointer and wrote ``k_offset += 1``: the loop never ended and the pointer moved.
"""

import re
import shutil

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool

SOURCE = """#include <metal_stdlib>
using namespace metal;
float total(device const float* k, uint n) {
    float s = 0.0;
    for (uint i = 0; i < n; ++i) { s += k[i]; }
    for (short k = 0; k < 4; ++k) { s += float(k); }
    return s + k[1];
}
uint words(constant uint* c, threadgroup uint* t) {
    uint s = 0;
    for (uint c = 0; c < 3; c++) { s += c; }
    for (int t = 3; t > 0; t -= 1) { s += uint(t); }
    return s + c[1] + t[1];
}
kernel void first(device float* k [[buffer(0)]], device float* o [[buffer(1)]], constant uint* c [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    threadgroup uint t[2];
    t[0] = 0; t[1] = 5;
    k += 1;
    float s = total(k, 3);
    for (short k = 0; k < 4; ++k) { s += float(k); }
    { float o = s * 2.0; o += 1.0; s = o; }
    for (int c = 0; c < 2; ++c) { s += 100.0; }
    o[i] = s + k[0] + 1000.0 * float(words(c, t));
}
"""


def test_a_local_that_hides_a_pointer_has_its_own_name(tmp_path):
    path = tmp_path / "program.metal"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    offsets = re.findall(r"\w+_offset (?:\+=|-=|=) .*?;|\w+_offset\+\+", code)
    moves = [text for text in offsets if "+=" in text or "-=" in text]
    assert moves == ["k_offset += int(1);"], code
    if shutil.which("dxc") is None:
        return
    shader, binary = tmp_path / "program.hlsl", tmp_path / "program.spv"
    shader.write_text(code, encoding="utf-8")
    command = ["dxc", "-T", "cs_6_2", "-enable-16bit-types", "-E", "CSMain", "-spirv"]
    command += [f"-DCROSSGL_WORKGROUP_SIZE_{axis}=1" for axis in "XYZ"]
    run_tool([*command, "-fspv-target-env=vulkan1.1", str(shader), "-Fo", str(binary)])
    k, c = [1.0, 2.0, 3.0, 4.0], [7, 8]
    total = sum(k[1:4]) + 6 + k[2]
    wanted = (total + 6) * 2 + 1 + 200 + k[1] + 1000 * (3 + 6 + c[1] + 5)
    buffers = [("f", k), ("f", [0.0] * 4), ("I", c)]
    assert run_compute(tmp_path, binary, buffers) == [k, [wanted] * 4, c]
