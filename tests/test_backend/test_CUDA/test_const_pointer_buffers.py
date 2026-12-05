"""A CUDA or HIP kernel's ``const T*`` parameter imports as a read-only CrossGL storage buffer.

The pointee of ``const T*`` cannot be written through it (C++ [dcl.type.cv]/4), so the buffer is ``read`` and the
targets declare it read-only; ``T* const`` makes only the pointer const, so its buffer stays ``read_write``.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.CUDA.buffer_memory_qualifiers import buffer_access

KERNEL = """
__global__ void k(const float* __restrict__ fin, float* o, float* const p, const int* idx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    o[i] = fin[idx[i]] + p[i];
}
"""


def _translate(tmp_path, suffix, backend):
    source = tmp_path / f"k.{suffix}"
    source.write_text(KERNEL)
    return crosstl.translate(str(source), backend=backend)


def _buffers(crossgl):
    return {
        line.split("var<storage, ")[1].split(">")[1].split(":")[0].strip(): (
            line.split("var<storage, ")[1].split(">")[0]
        )
        for line in crossgl.splitlines()
        if "var<storage, " in line
    }


@pytest.mark.parametrize(
    "type_text, access",
    [
        ("const float*", "read"),
        ("float const *", "read"),
        ("const float* __restrict__", "read"),
        ("const float* const", "read"),
        ("float* const", "read_write"),
        ("float*", "read_write"),
        ("const float**", "read_write"),
        ("float", "read_write"),
    ],
)
def test_buffer_access_reads_the_pointee_qualifier(type_text, access):
    assert buffer_access(type_text) == access


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_const_pointer_parameters_import_as_read_buffers(tmp_path, suffix):
    buffers = _buffers(_translate(tmp_path, suffix, "cgl"))
    assert buffers == {
        "fin": "read",
        "o": "read_write",
        "p": "read_write",
        "idx": "read",
    }


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_read_buffers_are_read_only_on_the_targets(tmp_path, suffix):
    # Spell every pointer declarator as "T *name", with or without clang-format.
    metal = re.sub(r" ?\* ?", " *", _translate(tmp_path, suffix, "metal"))
    assert re.search(
        r"const device float \*(?:__restrict )?fin \[\[buffer\(0\)\]\]", metal
    )
    assert "const device int *idx [[buffer(3)]]" in metal
    assert "device float *o [[buffer(1)]]" in metal
    assert "const device float *o" not in metal
    assert "const device float *p" not in metal
    hlsl = _translate(tmp_path, suffix, "directx")
    assert "StructuredBuffer<float> fin : register(t0);" in hlsl
    assert "RWStructuredBuffer<float> o" in hlsl
    glsl = _translate(tmp_path, suffix, "opengl")
    assert "restrict readonly buffer finBuffer" in glsl
    assert "readonly buffer oBuffer" not in glsl


@pytest.mark.skipif(shutil.which("glslangValidator") is None, reason="glslang")
def test_read_buffer_glsl_compiles(tmp_path):
    shader = tmp_path / "k.comp"
    shader.write_text(_translate(tmp_path, "cu", "opengl"))
    result = subprocess.run(
        ["glslangValidator", str(shader)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
