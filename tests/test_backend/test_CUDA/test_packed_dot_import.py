"""CUDA and HIP ``__dp4a`` imports as the HLSL packed dot product CrossGL declares.

The CUDA importer wrote ``dot4I8Packed(a, b) + c``, a name no generator declares, so
Metal, OpenGL, WGSL and even CUDA output refused the kernel. ``__dp4a`` is the packed
4x8-bit dot product plus an accumulator, which CrossGL spells ``dot4add_i8packed`` for
the signed overload and ``dot4add_u8packed`` for the unsigned one, with the packed
operands as ``uint`` bit patterns. The HIP importer kept ``__dp4a`` verbatim, which
only HIP and CUDA declare. CUDA and HIP output write the native intrinsic back.
"""

from __future__ import annotations

import pytest

import crosstl

SIGNED = """
__global__ void k(const int* a, const int* b, int* o) {
    int i = threadIdx.x;
    o[i] = __dp4a(a[i], b[i], o[i]);
}
"""

UNSIGNED = """
__global__ void k(const unsigned int* a, const unsigned int* b, unsigned int* o) {
    int i = threadIdx.x;
    o[i] = __dp4a(a[i], b[i], o[i]);
}
"""


def _translate(tmp_path, source, suffix, backend):
    path = tmp_path / f"dp4a{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(
        str(path), backend=backend, source_options={"threadgroup_size": (64, 1, 1)}
    )


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_dp4a_signed_imports_as_dot4add_i8packed(tmp_path, suffix):
    crossgl = _translate(tmp_path, SIGNED, suffix, "cgl")

    assert "dot4add_i8packed(uint(a[i]), uint(b[i]), o[i])" in crossgl
    assert "__dp4a" not in crossgl
    assert "dot4I8Packed" not in crossgl


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_dp4a_unsigned_imports_as_dot4add_u8packed(tmp_path, suffix):
    crossgl = _translate(tmp_path, UNSIGNED, suffix, "cgl")

    assert "dot4add_u8packed(a[i], b[i], o[i])" in crossgl
    assert "__dp4a" not in crossgl
    assert "dot4I8Packed" not in crossgl


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "backend", ["metal", "opengl", "wgsl", "directx", "slang", "cuda", "hip"]
)
@pytest.mark.parametrize("source", [SIGNED, UNSIGNED], ids=["signed", "unsigned"])
def test_dp4a_translates_to_each_backend(tmp_path, suffix, backend, source):
    generated = _translate(tmp_path, source, suffix, backend)

    if backend in {"cuda", "hip"}:
        assert "__dp4a(" in generated
        assert "dot4add_" not in generated
    if backend == "wgsl":
        assert "dot4I8Packed" in generated or "dot4U8Packed" in generated
    if backend in {"directx", "slang"}:
        assert "dot4add_i8packed" in generated or "dot4add_u8packed" in generated


def test_dp4a_literal_operands_default_to_the_signed_overload(tmp_path):
    source = """
    __global__ void k(int* o) {
        o[threadIdx.x] = __dp4a(0x01020304, 0x05060708, 9);
    }
    """

    crossgl = _translate(tmp_path, source, ".cu", "cgl")

    assert "dot4add_i8packed(uint(0x01020304), uint(0x05060708), 9)" in crossgl


def test_dp4a_unsigned_literal_accumulator_selects_the_unsigned_overload(tmp_path):
    source = """
    __global__ void k(unsigned int* o) {
        o[threadIdx.x] = __dp4a(0x01020304u, 0x05060708u, 9u);
    }
    """

    crossgl = _translate(tmp_path, source, ".cu", "cgl")

    assert "dot4add_u8packed(0x01020304u, 0x05060708u, 9u)" in crossgl
