"""Single-rounding OpenCL C fma on ES drivers that may split a precise operation."""

import os
import subprocess
import sys

import pytest

from tools.coverage import (
    execution,
    gles_compute,
    linking,
    opencl_compute,
    runner,
    validators,
)

_SCALAR = """__kernel void probe(__global float *values, __global float *outp) {
    float a = values[0];
    outp[0] = fma(a, values[1], values[2]);
}
"""
_BITS = "crossgl_matrix_round_bits"
_SOURCE = """__kernel __attribute__((reqd_work_group_size(1,1,1)))
void probe(__global uint *v, __global uint *o) {
    uint i = get_global_id(0);
    float a = as_float(v[i*3u]);
    float b = as_float(v[i*3u+1u]);
    float c = as_float(v[i*3u+2u]);
    float2 p = fma((float2)(a,b), (float2)(b,c), (float2)(c,a));
    float3 q = fma((float3)(a,b,c), (float3)(b,c,a), (float3)(c,a,b));
    float4 r = fma((float4)(a,b,c,a), (float4)(b,c,a,b), (float4)(c,a,b,-c));
    o[i*10u] = as_uint(fma(a,b,c));
    o[i*10u+1u] = as_uint(p.x); o[i*10u+2u] = as_uint(p.y);
    o[i*10u+3u] = as_uint(q.x); o[i*10u+4u] = as_uint(q.y); o[i*10u+5u] = as_uint(q.z);
    o[i*10u+6u] = as_uint(r.x); o[i*10u+7u] = as_uint(r.y);
    o[i*10u+8u] = as_uint(r.z); o[i*10u+9u] = as_uint(r.w);
}
"""


def _translate(source, backend="gles"):
    return runner.translate(source, ".cl", backend, "opencl")


def test_single_rounding_support_is_shared_by_all_widths():
    result = _translate(_SOURCE)
    assert result.startswith("#version 310 es")
    assert result.count("Berkeley SoftFloat") == 1
    assert result.count(f"uint {_BITS}(") == 1
    assert result.count(f"uintBitsToFloat({_BITS}(") == 10
    assert "findMSB(value.x)" in result
    assert "uint64" not in result and "double" not in result


@pytest.mark.parametrize("contraction", ["OFF", "ON"])
def test_explicit_fma_is_independent_of_contraction_and_evaluates_arguments_once(
    contraction,
):
    source = f"#pragma OPENCL FP_CONTRACT {contraction}\n" + _SCALAR.replace(
        "fma(a,", "fma(a++,"
    ).replace("values[2]);", "values[2]); outp[1] = a;")
    result = _translate(source)
    assert f"uint {_BITS}(" in result
    assert result.count("a++") == 1


def test_only_explicit_opencl_binary32_fma_uses_software_rounding_on_es():
    for replacement in ("mad(a, values[1], values[2])", "a * values[1] + values[2]"):
        assert _BITS not in _translate(
            _SCALAR.replace("fma(a, values[1], values[2])", replacement)
        )
    half = _translate(_SCALAR.replace("float", "half"))
    assert _BITS not in half and "crossgl_half_fma_float" in half
    user = _translate(
        "float fma(float x, float y, float z) { return x + y - z; }\n" + _SCALAR
    )
    assert _BITS not in user and "return ((x + y) - z);" in user
    desktop = _translate(_SCALAR, "opengl")
    assert _BITS not in desktop and "precise float result = fma(" in desktop
    assert " Fma " in _translate(_SCALAR, "vulkan")


def test_helper_text_respects_source_names_across_translations():
    original = _translate(_SCALAR)
    named = f"uint {_BITS}(uint i) {{ return i; }}\n" + _SCALAR.replace(
        "values[1]", f"values[{_BITS}(1u)]"
    )
    result = _translate(named)
    assert f"uint {_BITS}(uint i)" in result
    assert f"uintBitsToFloat({_BITS}_2(" in result
    shadow = _translate(
        "int findMSB(uint i) { return 1; }\n"
        + _SCALAR.replace("values[1]", "values[findMSB(1u)]")
    )
    assert "findMSB(value.x)" not in shadow
    assert "findMSB_(1u)" in shadow
    assert _translate(_SCALAR) == original


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires PoCL and llvmpipe",
)
def test_opencl_es_fma_matches_exact_integer_reference():
    subprocess.run(
        [sys.executable, "-m", "tests.coverage.test_opencl_es_fma"],
        env={**os.environ, "LIBGL_ALWAYS_SOFTWARE": "1"},
        timeout=90,
        check=True,
    )


def _run():
    import moderngl
    import numpy as np

    from tests.test_translator.test_fused_math import _oracle, _triples

    shader = _translate(_SOURCE)
    for language, code in (("opencl", _SOURCE), ("gles", shader)):
        check = validators.validate(language, code, "compute")
        assert check.accepted, check.log
    # The rounded product is exactly 1, but the fused sum is -2**-26.
    triples = [(0x3F800400, 0x3F7FF800, 0xBF800000), *_triples()]
    words = []
    for a, b, c in triples:
        x = _oracle(a, b, c)
        y = _oracle(b, c, a)
        z = _oracle(c, a, b)
        words.extend((x, x, y, x, y, z, x, y, z, _oracle(a, b, c ^ 0x80000000)))
    assert words[0] == 0xB2800000
    expected = np.array(words, np.uint32)
    values = np.array(triples, np.uint32)
    guard = np.full(len(words) + 8, execution._UNWRITTEN, np.uint32)
    native = opencl_compute._dispatch(
        opencl_compute._device(), _SOURCE, [values], guard, grid=((len(triples),), (1,))
    )
    assert native is not None
    api, major, minor = linking.CONTEXTS["gles"]
    driver = linking._Context(api, major, minor)
    assert driver.identity(api) == f"{api}-llvmpipe"
    assert driver.link(linking.SHADER_TYPES["compute"], shader)["status"] == "linked"
    reads, _ = gles_compute._readbacks(
        moderngl.get_context(),
        shader,
        [values.tobytes()],
        guard.tobytes(),
        [None],
        groups=len(triples),
    )
    ((data, changed),) = reads
    assert not changed
    actual = np.frombuffer(data, np.uint32)
    np.testing.assert_array_equal(actual[len(words) :], guard[len(words) :])
    # Compare every bit, including zero signs. Arithmetic NaNs have no fixed payload.
    defined = ~np.isnan(expected.view(np.float32))
    for result in (native, actual[: len(words)]):
        np.testing.assert_array_equal(result[defined], expected[defined])
        assert np.isnan(result[~defined].view(np.float32)).all()


if __name__ == "__main__":
    _run()
