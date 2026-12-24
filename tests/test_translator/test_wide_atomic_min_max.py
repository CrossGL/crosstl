"""HLSL and SPIR-V output of CrossGL's 64-bit unsigned atomicMax and atomicMin.

``atomicMax`` and ``atomicMin`` on a ``uint64_t`` storage buffer used to be refused by both
generators, although each target can express them: HLSL ``InterlockedMax``/``InterlockedMin`` on
``RWStructuredBuffer<uint64_t>`` (shader model 6.6) and SPIR-V ``OpAtomicUMax``/``OpAtomicUMin``
on a 64-bit integer with the ``Int64Atomics`` capability. GLSL and Metal already lower the same
calls (``GL_NV_shader_atomic_int64`` and ``atomic_max_explicit`` on ``atomic_ulong``); the other
64-bit atomic operations and signed 64-bit targets stay refused here.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import textwrap

import pytest

import crosstl
from crosstl.translator.codegen.spirv_refusals import SpirvLoweringRefused
from crosstl.translator.refusals import DirectXRefusal

CROSSGL = textwrap.dedent("""\
    shader Max64 {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer uint* values;
            buffer uint64_t* result;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                atomicMax(result[0], uint64_t(values[i]));
                atomicMin(result[1], uint64_t(values[i]));
            }
        }
    }
    """)


def _translate(tmp_path, source, backend):
    path = tmp_path / "shader.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _spirv_val(tmp_path, assembly):
    if not (shutil.which("spirv-as") and shutil.which("spirv-val")):
        return
    text = tmp_path / "out.spvasm"
    text.write_text(assembly, encoding="utf-8")
    binary = tmp_path / "out.spv"
    subprocess.run(
        ["spirv-as", "--target-env", "vulkan1.1", str(text), "-o", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["spirv-val", "--target-env", "vulkan1.1", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )


def test_hlsl_wide_atomic_min_and_max_use_interlocked(tmp_path):
    hlsl = _translate(tmp_path, CROSSGL, "directx")

    assert "RWStructuredBuffer<uint64_t> result" in hlsl
    assert "InterlockedMax(result[0], uint64_t(values[i]));" in hlsl
    assert "InterlockedMin(result[1], uint64_t(values[i]));" in hlsl


def test_hlsl_wide_atomic_result_is_the_original_value(tmp_path):
    source = CROSSGL.replace(
        "atomicMax(result[0], uint64_t(values[i]));",
        "uint64_t old = atomicMax(result[0], uint64_t(values[i]));\n"
        "                result[2] = old;",
    )
    hlsl = _translate(tmp_path, source, "directx")

    # InterlockedMax writes the original value through its out argument.
    assert re.search(
        r"InterlockedMax\(result\[0\], uint64_t\(values\[i\]\), old\);", hlsl
    ), hlsl


def test_hlsl_wide_atomic_converts_a_32_bit_value(tmp_path):
    source = CROSSGL.replace(
        "atomicMax(result[0], uint64_t(values[i]));",
        "atomicMax(result[0], values[i]);",
    )
    hlsl = _translate(tmp_path, source, "directx")

    assert "InterlockedMax(result[0], uint64_t(values[i]));" in hlsl


def test_hlsl_wide_atomic_on_a_buffer_block_member(tmp_path):
    # A struct member of a GLSL buffer block reaches HLSL as a byte-address
    # buffer element, so the interlocked operation takes a byte offset.
    path = tmp_path / "block.comp"
    path.write_text(
        textwrap.dedent("""\
            #version 450
            #extension GL_ARB_gpu_shader_int64 : require
            #extension GL_EXT_shader_atomic_int64 : require
            struct S { uint64_t hi; uint64_t lo; };
            layout(std430, binding = 0) buffer B { S s; uint64_t data[]; } b;
            layout(local_size_x = 1) in;
            void main() {
                atomicMax(b.s.hi, uint64_t(gl_GlobalInvocationID.x));
                atomicMin(b.s.lo, uint64_t(1));
            }
            """),
        encoding="utf-8",
    )
    hlsl = crosstl.translate(str(path), backend="directx", format_output=False)

    assert "buffer.InterlockedMax(offset, value, original);" in hlsl
    assert "buffer.InterlockedMin(offset, value, original);" in hlsl
    assert "uint64_t __crossgl_byteaddress_atomic_max_uint64_t(" in hlsl


def test_spirv_wide_atomic_min_and_max_use_int64_atomics(tmp_path):
    spirv = _translate(tmp_path, CROSSGL, "vulkan")

    assert "OpCapability Int64\n" in spirv
    assert "OpCapability Int64Atomics\n" in spirv
    assert re.search(r"%\d+ = OpTypeInt 64 0\n", spirv), spirv
    assert "OpAtomicUMax" in spirv
    assert "OpAtomicUMin" in spirv
    _spirv_val(tmp_path, spirv)


def test_spirv_wide_atomic_result_is_the_original_value(tmp_path):
    source = CROSSGL.replace(
        "atomicMax(result[0], uint64_t(values[i]));",
        "uint64_t old = atomicMax(result[0], uint64_t(values[i]));\n"
        "                result[2] = old;",
    )
    spirv = _translate(tmp_path, source, "vulkan")

    assert "OpAtomicUMax" in spirv
    _spirv_val(tmp_path, spirv)


@pytest.mark.parametrize(
    ("replacement", "backend", "error"),
    [
        (
            "atomicAdd(result[0], uint64_t(values[i]));",
            "directx",
            DirectXRefusal,
        ),
        (
            "atomicAdd(result[0], uint64_t(values[i]));",
            "vulkan",
            SpirvLoweringRefused,
        ),
    ],
)
def test_other_wide_atomics_stay_refused(tmp_path, replacement, backend, error):
    source = CROSSGL.replace("atomicMax(result[0], uint64_t(values[i]));", replacement)
    with pytest.raises(error, match="atomicAdd"):
        _translate(tmp_path, source, backend)


@pytest.mark.parametrize(
    ("backend", "error"),
    [("directx", DirectXRefusal), ("vulkan", SpirvLoweringRefused)],
)
def test_signed_wide_atomic_max_stays_refused(tmp_path, backend, error):
    source = CROSSGL.replace("buffer uint64_t* result;", "buffer int64_t* result;")
    source = source.replace("uint64_t(values[i])", "int64_t(values[i])")
    with pytest.raises(error, match="atomicMax"):
        _translate(tmp_path, source, backend)
