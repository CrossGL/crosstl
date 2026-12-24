"""64-bit subscripts without a proved range in GLSL output, which takes 32-bit ones.

The index of an element converts unchanged. An index outside 32 bits is saturated, so it does not turn into the low
half of its bits, which could name another element.
"""

import re
import shutil
import subprocess

import numpy as np
import pytest

import crosstl
from crosstl.translator.codegen.opengl_values import OpenGLIndexTypeError
from tests.conformance.runtimes import provision

COUNT = 8
KERNEL = """#include <metal_stdlib>
using namespace metal;
kernel void k(device float* a [[buffer(0)]], device const long* at [[buffer(1)]],
              device const ulong* from [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float table[4] = {1, 2, 3, 4};
    long to = at[i] * 2 - 6;
    if (to >= 0) { a[to] = a[from[i] + 8] + table[from[i] & 3]; }
}
"""


def _translate(tmp_path, source, suffix="metal", **options):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(source)
    return crosstl.translate(
        str(path), backend="opengl", format_output=False, **options
    )


def test_elements_are_reached_through_64_bit_indexes(tmp_path):
    code = _translate(tmp_path, KERNEL)
    glslang = shutil.which("glslangValidator")
    if glslang is None:
        pytest.skip("glslangValidator is not installed")
    shader, binary = tmp_path / "out.comp", tmp_path / "out.spv"
    shader.write_text(code)
    command = [glslang, "-V", "--target-env", "vulkan1.1", "-S", "comp"]
    built = subprocess.run(
        [*command, str(shader), "-o", str(binary)], capture_output=True, text=True
    )
    assert built.returncode == 0, built.stdout + code
    provisioned = provision("vulkan-lavapipe")
    runner = dict(provisioned.env or {}).get("CROSSTL_CONFORMANCE_VKRUN")
    if not provisioned.available or provisioned.mode != "host" or not runner:
        pytest.skip("no host Vulkan runtime with vkrun")
    at = np.array([3, 0, 5, 1, 6, 4, 2, 0], "<i8")
    source = np.array([0, 1, 2, 3, 4, 5, 6, 7], "<u8")
    values = np.arange(16, dtype="<f4") * 10
    paths = []
    for index, array in enumerate((values, at, source)):
        paths.append(tmp_path / f"buffer{index}.bin")
        paths[-1].write_bytes(array.tobytes())
    ran = subprocess.run(
        [runner, str(binary), "main", str(COUNT), "1", "1"]
        + [f"{index}:inout:{path}" for index, path in enumerate(paths)],
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(provisioned.env),
    )
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    expected = values.copy()
    for to, origin in zip(at * 2 - 6, source):
        if to >= 0:
            expected[to] = values[origin + 8] + 1 + origin % 4
    result = np.frombuffer(paths[0].read_bytes(), "<f4")
    np.testing.assert_array_equal(result, expected)


def test_an_unproved_index_is_saturated(tmp_path):
    code = _translate(tmp_path, KERNEL)
    assert re.search(r"a\[uint\(min\(uint64_t\(to\), 0xFFFFFFFFul\)\)\] =", code), code


def test_a_proved_index_converts_directly(tmp_path):
    source = KERNEL.replace("long to = at[i] * 2 - 6;", "long to = long(i & 3u);")
    code = _translate(tmp_path, source)
    assert "min(uint64_t(to)" not in code, code


def test_a_constant_index_out_of_range_is_refused(tmp_path):
    source = KERNEL.replace("table[from[i] & 3]", "table[ulong(4)]")
    with pytest.raises(OpenGLIndexTypeError, match="out of range"):
        _translate(tmp_path, source)
