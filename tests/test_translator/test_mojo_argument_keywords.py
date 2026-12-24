"""Mojo's argument conventions and ``del`` do not name an argument (``def f(out: Float32)`` does not parse).

A GLSL block ``buffer Out { float o[]; }`` without an instance name becomes a variable ``out``, a kernel argument.
"""

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Read { float f[]; };
layout(std430, binding = 1) buffer Out { float o[]; };
float scale(float deinit, float mut) { return deinit * mut; }
float half_of(uint i) { return f[i] * 0.5; }
void main() {
    uint i = gl_GlobalInvocationID.x;
    float del = half_of(i);
    o[i] = scale(del, f[0]);
}
"""


def test_argument_keywords_are_renamed(tmp_path):
    path = tmp_path / "shader.comp"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="mojo", format_output=False)
    assert (
        "def compute_main(read_: UnsafePointer[Float32, MutAnyOrigin], out_: " in code
    )
    assert "def scale(deinit_: Float32, mut_: Float32)" in code
    assert "var del_: Float32 = half_of(i, read_)" in code
    if not validators.available("mojo"):
        pytest.skip("Mojo is not installed")
    verdict = validators.validate("mojo", code, "compute")
    assert verdict.accepted, verdict.log
