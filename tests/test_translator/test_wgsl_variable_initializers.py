"""WGSL output keeps the value of an initialized buffer variable, or refuses it.

WGSL allows an initializer only in the private and function address spaces. The generator used to drop the
initializer of a ``uniform`` or ``storage`` variable, so ``__constant__ float KC = 4.0f;`` from CUDA became the bare
``var<uniform> KC: f32;`` and the kernel read the host's buffer instead of 4.0 (#3558). A CrossGL ``var<uniform>``
with an initializer is the program constant the other generators write, so it is a WGSL ``const``; a GLSL-style
uniform default and an initialized storage buffer have no WGSL spelling and are refused.
"""

import shutil
import subprocess
import textwrap

import pytest

import crosstl
from crosstl.translator.refusals import WGSLRefusal


def check_with_naga(tmp_path, output):
    if shutil.which("naga"):
        (tmp_path / "out.wgsl").write_text(output)
        checked = subprocess.run(
            ["naga", "out.wgsl"], cwd=tmp_path, capture_output=True, text=True
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr


def translate(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(textwrap.dedent(source))
    return crosstl.translate(str(path), backend="wgsl", format_output=False)


def test_initialized_uniform_address_space_variable_is_a_constant(tmp_path):
    output = translate(
        tmp_path,
        "probe.cgl",
        """
        @group(0) @binding(0) var<uniform> K: vec2<f32> = vec2<f32>(1.0, 2.0);
        @compute @workgroup_size(1)
        fn k(@group(0) @binding(1) var<storage, read_write> values: array<f32>) {
            values[0] = values[0] * K.y;
        }
        """,
    )
    assert "const K: vec2<f32> = vec2<f32>(1.0, 2.0);" in output
    assert "var<uniform> K" not in output
    check_with_naga(tmp_path, output)


def test_initialized_cuda_constant_keeps_its_value(tmp_path):
    output = translate(
        tmp_path,
        "kernel.cu",
        """
        __constant__ float KC = 4.0f;
        extern "C" __global__ void k(float* values) {
            unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
            values[i] = values[i] * KC;
        }
        """,
    )
    assert "const KC: f32 = 4.0;" in output
    assert "var<uniform> KC" not in output
    check_with_naga(tmp_path, output)


def test_uninitialized_uniform_address_space_variable_stays_a_uniform(tmp_path):
    output = translate(
        tmp_path,
        "probe.cgl",
        """
        @group(0) @binding(0) var<uniform> K: f32;
        @compute @workgroup_size(1)
        fn k(@group(0) @binding(1) var<storage, read_write> values: array<f32>) {
            values[0] = values[0] * K;
        }
        """,
    )
    assert "@group(0) @binding(0)\nvar<uniform> K: f32;" in output
    check_with_naga(tmp_path, output)


@pytest.mark.parametrize(
    "declaration, message",
    [
        (
            "uniform float a = 4.0;",
            "WGSL uniform variable 'a' cannot take an initializer",
        ),
        (
            "@group(0) @binding(2) var<storage, read_write> a: f32 = 4.0;",
            "WGSL storage variable 'a' cannot take an initializer",
        ),
    ],
)
def test_buffer_variable_initializer_without_wgsl_spelling_is_refused(
    tmp_path, declaration, message
):
    source = f"""
        shader Probe {{
            buffer float* v;
            {declaration}
            compute {{
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                void main() {{
                    uint i = gl_GlobalInvocationID.x;
                    v[i] = v[i] * a;
                }}
            }}
        }}
        """
    with pytest.raises(WGSLRefusal, match=message):
        translate(tmp_path, "probe.cgl", source)
