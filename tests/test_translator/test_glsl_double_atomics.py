"""GLSL output of ``double``: atomics on its 64-bit word, since no GLSL atomic function takes one, and ``fmin``."""

import shutil
import subprocess

import pytest

import crosstl

GLSLANG = shutil.which("glslangValidator")

CUDA = """
struct Slot {{ double sum; float other; int count; }};
extern "C" __global__ void update(double* out, Slot* slots, const double* in, float* small) {{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    {body}
}}
"""


def translate(tmp_path, body):
    path = tmp_path / "kernel.cu"
    path.write_text(CUDA.format(body=body))
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    if GLSLANG:
        shader = tmp_path / "kernel.comp"
        shader.write_text(code)
        run = subprocess.run(
            [GLSLANG, "-S", "comp", str(shader)], capture_output=True, text=True
        )
        assert run.returncode == 0, run.stdout + code
    return code


@pytest.mark.parametrize(
    ("body", "stored"),
    [
        ("atomicAdd(out + (i & 3), in[i]);", " + "),
        ("atomicMax(&out[i & 3], in[i]);", "max("),
        ("atomicMin(&out[i & 3], in[i]);", "min("),
        ("atomicAdd(&slots[i].sum, 2.5f);", " + "),
    ],
)
def test_a_double_is_updated_by_compare_and_exchange(tmp_path, body, stored):
    code = translate(tmp_path, body)
    assert "#extension GL_NV_shader_atomic_int64 : require" in code
    assert "atomicCompSwap(" in code
    assert "atomicAdd(" not in code
    line = next(line for line in code.splitlines() if "atomicCompSwap(" in line)
    assert "doubleBitsToUint64(" in line and stored in line


def test_other_uses_of_the_buffer_convert_its_words(tmp_path):
    body = """
    double old = atomicExch(&out[i], 3.0);
    out[5] += 1.0; out[6] = old * out[7]; out[8]++;
    """
    code = translate(tmp_path, body)
    assert "buffer out_Buffer { uint64_t out_[]; };" in code
    assert "atomicExchange(" in code
    assert "uint64BitsToDouble(out_[7])" in code


def test_doubles_beside_atomic_floats_stay_doubles(tmp_path):
    code = translate(
        tmp_path, "atomicAdd(&slots[i].other, 1.0f); slots[i].sum = in[i];"
    )
    assert "double sum;" in code
    assert "uint64_t" not in code


def test_a_program_changes_floats_and_doubles(tmp_path):
    code = translate(tmp_path, "atomicAdd(&small[i], 1.0f); atomicAdd(&out[i], 1.0);")
    assert "buffer smallBuffer { uint small[]; };" in code
    assert "buffer out_Buffer { uint64_t out_[]; };" in code


@pytest.mark.parametrize("call", ["fmax(small[i], out[i])", "fmin(out[i], small[i])"])
def test_the_minimum_of_a_float_and_a_double_is_a_double(tmp_path, call):
    code = translate(tmp_path, f"out[i] = {call}; out[i + 1] = fmax(0.0, out[i]);")
    assert "double(small[i])" in code
    assert "crossgl_fmax_double(" in code
