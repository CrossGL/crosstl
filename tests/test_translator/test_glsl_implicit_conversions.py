"""GLSL's implicit conversions in built-in calls and its scalar constructors from vectors, on other targets."""

import re
import shutil
import subprocess

import numpy as np
import pytest

import crosstl
from tests.conformance.runtimes import provision
from tests.kernel_value_helpers import vulkan_environment

COUNT = 4
SOURCE = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer O { float o[]; };
layout(std430, binding = 1) readonly buffer I { int n[]; };
layout(std430, binding = 2) readonly buffer U { uint u[]; };
void main() {
    int index = int(gl_GlobalInvocationID);
    int at = 12 * index;
    o[at] = sqrt(n[index]);
    o[at + 1] = pow(2, n[index]);
    o[at + 2] = max(n[index], 2.5);
    o[at + 3] = mix(1, n[index], 0.5);
    o[at + 4] = dot(vec2(1.5), ivec2(n[index], 2));
    o[at + 5] = length(ivec2(3 * index, 4 * index));
    o[at + 6] = float(max(n[index], u[index]));
    o[at + 7] = float(uint(ivec2(n[index], 2)));
    o[at + 8] = float(vec3(gl_GlobalInvocationID) * 2.5);
    o[at + 9] = bool(ivec2(index, 1)) ? 1.0 : 2.0;
    o[at + 10] = clamp(n[index], 0.0, 5.0);
    o[at + 11] = mix(n[index], 7, index > 1);
}
"""


def _translate(tmp_path, backend, source=SOURCE, name="kernel.comp"):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


def _run(tmp_path, assembly, *arrays):
    if shutil.which("spirv-as") is None:
        pytest.skip("spirv-as is not on PATH")
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(assembly)
    built = subprocess.run(
        ["spirv-as", "--target-env", "vulkan1.1", str(text), "-o", str(binary)],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    provisioned = provision("vulkan-lavapipe")
    runner = dict(provisioned.env or {}).get("CROSSTL_CONFORMANCE_VKRUN")
    if not provisioned.available or provisioned.mode != "host" or not runner:
        pytest.skip("no host Vulkan runtime with vkrun")
    paths = [tmp_path / f"buffer{index}.bin" for index in range(len(arrays))]
    for path, array in zip(paths, arrays):
        path.write_bytes(array.tobytes())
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


def test_spirv_computes_what_glsl_does(tmp_path):
    n = np.array([4, 9, 1, 16], "<i4")
    u = np.array([7, 2, 3, 20], "<u4")
    out = _run(
        tmp_path, _translate(tmp_path, "vulkan"), np.zeros(12 * COUNT, "<f4"), n, u
    )
    index = np.arange(COUNT)
    expected = np.stack(
        [
            np.sqrt(n),
            2.0**n,
            np.maximum(n, 2.5),
            (1 + n) / 2,
            1.5 * n + 3,
            5 * index,
            np.maximum(n, u),
            n,
            2.5 * index,
            np.where(index != 0, 1, 2),
            np.clip(n, 0, 5),
            np.where(index > 1, 7, n),
        ],
        axis=1,
    )
    np.testing.assert_allclose(out.reshape(COUNT, 12), expected, rtol=1e-5)


@pytest.mark.parametrize("backend", ["cuda", "hip", "rust", "mojo", "metal", "wgsl"])
def test_other_targets_take_the_converted_calls(tmp_path, backend):
    code = re.sub(r"\s+", "", _translate(tmp_path, backend))
    assert not re.search(r"(pow|powf|power)\(2,", code), code


@pytest.mark.parametrize("backend", ["opengl", "cgl"])
def test_glsl_and_crossgl_output_keep_the_calls(tmp_path, backend):
    code = _translate(tmp_path, backend)
    assert "length(ivec2(" in code and "int(gl_GlobalInvocationID)" in code, code


def test_a_function_of_the_program_keeps_its_arguments(tmp_path):
    source = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer O { int o[]; };
int step(int a, int b) { return a + b; }
void main() { o[0] = step(o[1], 2); }
"""
    assert re.search(
        r"step\w*\(o\w*\.o\[1\], 2\)", _translate(tmp_path, "wgsl", source)
    )


def test_helpers_convert_the_stage_inputs_they_read(tmp_path):
    source = """#version 450
layout(location = 0) flat in uint which;
layout(location = 1) in vec2 uv;
layout(location = 0) out vec4 colour;
layout(set = 0, binding = 0) uniform sampler2D textures[4];
vec4 read() { return texture(textures[uint(round(which))], uv); }
void main() { colour = read(); }
"""
    code = _translate(tmp_path, "vulkan", source, "shader.frag")
    assert "OpConvertUToF" in code and " Round " in code, code
