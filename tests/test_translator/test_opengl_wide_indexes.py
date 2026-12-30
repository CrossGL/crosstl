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
from crosstl.project import ProjectConfig, translate_project
from crosstl.translator.codegen.opengl_values import OpenGLIndexTypeError
from tests.conformance.runtimes import provision
from tests.kernel_value_helpers import vulkan_environment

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


def _run(tmp_path, code, *arrays):
    """The first of the buffers ``arrays`` after ``COUNT`` invocations of ``code``."""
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
    paths = []
    for index, array in enumerate(arrays):
        paths.append(tmp_path / f"buffer{index}.bin")
        paths[-1].write_bytes(array.tobytes())
    ran = subprocess.run(
        [runner, str(binary), "main", str(COUNT), "1", "1"]
        + [f"{index}:inout:{path}" for index, path in enumerate(paths)],
        capture_output=True,
        text=True,
        timeout=120,
        env=vulkan_environment(dict(provisioned.env)),
    )
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    return np.frombuffer(paths[0].read_bytes(), arrays[0].dtype)


def test_elements_are_reached_through_64_bit_indexes(tmp_path):
    at = np.array([3, 0, 5, 1, 6, 4, 2, 0], "<i8")
    source = np.arange(COUNT, dtype="<u8")
    values = np.arange(16, dtype="<f4") * 10
    expected = values.copy()
    for to, origin in zip(at * 2 - 6, source):
        if to >= 0:
            expected[to] = values[origin + 8] + 1 + origin % 4
    result = _run(tmp_path, _translate(tmp_path, KERNEL), values, at, source)
    np.testing.assert_array_equal(result, expected)


ADVANCED = """#include <metal_stdlib>
using namespace metal;
float pick(device const float* row, long step, uint i) { row += step * long(i); return row[step - 1] + *row; }
kernel void k(device float* o [[buffer(0)]], device const float* a [[buffer(1)]],
              device const long* step [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    device const float* p = a + step[0] * 9;
    p -= step[0] * 5;
    p += step[1];
    device const float* q = &a[step[2] + long(i)];
    o[i] = p[long(i) - step[1]] + 100 * pick(a, step[2], i) + 10000 * q[-step[2]];
}
"""


def test_advanced_pointers_reach_their_elements(tmp_path):
    """The offsets the pointer passes through do not all fit 32 bits; the element it ends at does."""
    values = np.arange(32, dtype="<f4")
    steps = np.array([2, 1 << 33, 3], "<i8")
    index = np.arange(COUNT)
    row = 3 * index
    expected = (8 + index) + 100 * (values[row + 2] + values[row]) + 10000 * index
    code = _translate(tmp_path, ADVANCED)
    result = _run(tmp_path, code, np.zeros(COUNT, "<f4"), values, steps)
    np.testing.assert_array_equal(result, expected.astype("<f4"))


@pytest.mark.parametrize("source", [KERNEL, ADVANCED], ids=["index", "pointer"])
def test_a_proof_can_be_asked_for(tmp_path, source):
    with pytest.raises(OpenGLIndexTypeError, match="index range|range unproven"):
        _translate(tmp_path, source, index_ranges="proved")


def test_the_policy_is_checked(tmp_path):
    with pytest.raises(ValueError, match="'assumed' or 'proved'"):
        _translate(tmp_path, KERNEL, index_ranges="trusted")


@pytest.mark.parametrize(
    ("options", "status"), [({}, "failed"), ({"index_ranges": "assumed"}, "translated")]
)
def test_projects_ask_for_a_proof_by_default(tmp_path, options, status):
    (tmp_path / "kernel.metal").write_text(KERNEL)
    config = ProjectConfig(
        root=tmp_path,
        source_roots=(".",),
        include_patterns=("*.metal",),
        targets=("opengl",),
        output_dir="out",
        source_options={"metal": {"target_options": {"opengl": options}}},
    )
    (artifact,) = translate_project(config).to_json()["artifacts"]
    assert artifact["status"] == status, artifact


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
