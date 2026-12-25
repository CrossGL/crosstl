"""A CUDA ``__constant__`` vector whose brace-list initializer is computed is inlined at each read as its components.

The coverage probe ``constant-expression`` declares ``__constant__ float2 V = {1.0f * S, 2.0f * S};`` and reads ``V.x``.
CrossGL reads the uniform's initializer at each read, so the read became ``make_float2({...}).x``: nvcc rejects
the brace list as an argument of ``make_float2`` ("too many initializer values"). The read must pass the components.
"""

import pytest

import crosstl
from crosstl.translator.codegen.specialization_constants import (
    SpecializationConstantError,
)

PROBE = """
constexpr int N = 3;
constexpr int M = N * 2 + 1;
constexpr float S = (float)(M) * 0.5f;
__constant__ float2 V = {1.0f * S, 2.0f * S};
extern "C" __global__ void probe(float* fin, float* outp) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    float2 w = make_float2(V.x * fin[i], V.y * fin[i]);
    outp[i] = fin[i] * S + w.y * 16.0f + (float)(M + N) * 256.0f;
}
"""


def test_cuda_round_trip_passes_vector_components_not_a_brace_list(tmp_path):
    probe = tmp_path / "probe.cu"
    probe.write_text(PROBE)
    crossgl = tmp_path / "probe.cgl"
    crossgl.write_text(
        crosstl.translate(str(probe), backend="cgl", format_output=False)
    )

    cuda_code = crosstl.translate(str(crossgl), backend="cuda", format_output=False)

    assert "make_float2({" not in cuda_code
    assert "make_float2((1.0f * S), (2.0f * S)).x" in cuda_code


def _round_trip(tmp_path, source):
    probe = tmp_path / "probe.cu"
    probe.write_text(source)
    crossgl = tmp_path / "probe.cgl"
    crossgl.write_text(
        crosstl.translate(str(probe), backend="cgl", format_output=False)
    )
    return crosstl.translate(str(crossgl), backend="cuda", format_output=False)


def test_cuda_vector_brace_list_with_wrong_length_raises(tmp_path):
    source = PROBE.replace(
        "{1.0f * S, 2.0f * S}", "{1.0f * S, 2.0f * S, 3.0f * S}"
    )
    with pytest.raises(SpecializationConstantError, match="one value per component"):
        _round_trip(tmp_path, source)


def test_cuda_vector_brace_list_with_nested_list_raises(tmp_path):
    source = PROBE.replace("{1.0f * S, 2.0f * S}", "{{1.0f * S}, 2.0f * S}")
    with pytest.raises(SpecializationConstantError, match="one value per component"):
        _round_trip(tmp_path, source)


def test_cuda_scalar_brace_list_is_inlined_as_before(tmp_path):
    # A scalar is not a vector: its brace list is inlined at each read as it was before this fix, without a guard.
    source = """
constexpr float S = 1.5f;
__constant__ float F = {1.0f * S};
extern "C" __global__ void probe(float* fin, float* outp) {
    outp[0] = F * fin[0];
}
"""
    cuda_code = _round_trip(tmp_path, source)

    assert "static_cast<float>({(1.0f * S)})" in cuda_code
