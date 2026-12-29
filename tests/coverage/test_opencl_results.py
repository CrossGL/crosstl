"""Both scalar results from OpenCL C math calls must be observable on PoCL."""

import os
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, opencl_compute, opencl_results, probes, runner
from tools.coverage.features import opencl
from tools.coverage.model import Param, Result, Signature, Type

_HEADER = """
// OpenCL v1.1/1.2/2.0 s6.13.2 - Math functions
float __ovld fract(float, float*);
float __ovld frexp(float, int*);
float __ovld lgamma_r(float, int*);
float __ovld modf(float, float*);
float __ovld remquo(float, float, int*);
float __ovld sincos(float, float*);
"""
_NAMES = ("fract", "frexp", "lgamma_r", "modf", "remquo", "sincos")


@pytest.fixture(scope="module")
def catalog():
    return {f.name: opencl.counterpart(f, set()) for f in opencl.parse(_HEADER)}


@pytest.mark.parametrize("name", _NAMES)
def test_secondary_value_is_read_after_the_native_or_crossgl_call(catalog, name):
    f = catalog[name]
    assert opencl_results.accepts(f)
    pointer = "a2" if name == "remquo" else "a1"
    native = probes.build(f, "opencl").source
    crossgl = probes.build(f, "crossgl").source
    assert "__global float2* outp" in native
    assert "buffer vec2* outp" in crossgl
    assert f"&{pointer});" in native
    assert f"outp[i] = (float2)(r, (float){pointer});" in native
    assert f"outp[i] = vec2(r, float({pointer}));" in crossgl
    for source in (native, crossgl):
        assert source.index(f"r = {name}(") < source.index("outp[i] = ")
    for language in ("opencl", "crossgl"):
        assert f"{name}(" not in probes.build(f, language, baseline=True).source


def test_only_known_pairs_get_a_two_word_output(catalog):
    f = catalog["remquo"]
    native = probes.build(f, "opencl").source
    row = Result(f, "input", "supported", sources=(native, native))
    assert opencl_compute.accepts(row)
    assert not opencl_compute.accepts(replace(row, into="hlsl"))
    assert not opencl_compute.accepts(replace(row, reference="opencl"))
    for change in (
        {"signature": Signature(Type("float"), (Param(Type("float")),))},
        {"stage": "fragment"},
        {"name": "pow"},
        {"group": "common"},
        {"target": "vulkan"},
        {"extension": "other"},
    ):
        assert not opencl_compute.accepts(replace(row, feature=replace(f, **change)))
    for mutated in (
        native.replace("float* fin", "int* iin").replace("fin[", "iin["),
        native.replace("float2* outp", "float* outp"),
        native.replace("float2* outp", "float4* outp"),
        native.replace("outp[i]", "outp[i + 1u]"),
    ):
        assert mutated != native
        assert not opencl_compute.accepts(replace(row, sources=(native, mutated)))
        assert not opencl_compute.accepts(replace(row, sources=(mutated, mutated)))
    assert not opencl_compute.output_difference(native, native, f)
    wider = native.replace("float2* outp", "float4* outp")
    assert not opencl_compute.output_difference(native, wider)
    assert not opencl_compute.output_difference(native, wider, replace(f, name="pow"))
    assert "4 words instead of two words" in opencl_compute.output_difference(
        native, wider, f
    )


@pytest.mark.parametrize("name", _NAMES)
def test_check_both_native_lanes_even_when_the_same_fault_affects_both_kernels(name):
    inputs = opencl_compute._input(name, "math", "fin")
    expected = opencl_results.prepare(name, inputs, execution.THREADS)
    assert expected.shape == (2 * execution.THREADS,) and np.isfinite(expected).all()
    assert (inputs < 0).any() and (inputs > 0).any()
    assert (expected[1::2] < 0).any() and (expected[1::2] > 0).any()

    def check(words):
        return opencl_results.native_difference(
            name,
            words,
            expected,
            execution._UNWRITTEN,
            execution._ROUNDING * execution._LARGEST_DOT,
        )

    words = expected.view(np.uint32)
    assert not check(words)
    assert check(words[:-1]) and check(expected)
    for i in (0, 1, len(words) - 2, len(words) - 1):
        for bad in (execution._UNWRITTEN, 0x7FC00000, 0x7F800000, 0x42F60000):
            altered = words.copy()
            altered[i] = bad
            assert f"Native word {i} " in check(altered)
    if name != "sincos":
        altered = words.copy()
        altered[1] ^= np.uint32(1)
        assert check(altered)
    if name in ("remquo", "modf"):
        negative_zero = np.flatnonzero(words == 0x80000000)
        assert negative_zero.size
        altered = words.copy()
        altered[negative_zero[0]] = 0
        assert check(altered)


def _roundtrip(f):
    native = probes.build(f, "opencl")
    hub = runner.translate(native.source, native.suffix, "cgl", "opencl")
    generated = runner.translate(hub, ".cgl", "opencl", "cgl")
    return Result(f, "input", "supported", sources=(native.source, generated))


def test_helper_layout_requires_the_private_scalar_and_direct_call(catalog):
    row = _roundtrip(catalog["modf"])
    native, original = row.sources
    assert opencl_compute.accepts(row)
    assert not opencl_compute.accepts(_roundtrip(catalog["sincos"]))
    helper = "cgl_rule_builtin_out_modf_f32"
    for changed in (
        original.replace(helper, "other"),
        original.replace("float* whole", "int* whole"),
        original.replace("(*whole)", "whole[1]"),
        original.replace("(*whole)", "*(whole + 1)"),
        original.replace("(*whole)", "(*whole++)"),
        original.replace("trunc(x)", f"{helper}(x, whole)"),
        original.replace("trunc(x)", "other(x)"),
        original.replace("float kept", "while (x) {} float kept"),
        original.replace("&a1", "&fin[i]"),
        original.replace("&a1", "&a0"),
        original.replace("float a1;", "float a1; float* arg = &a1;"),
        original.replace("float kept", "#define whole other\n    float kept"),
        original.replace("__kernel", "float other(float x) { return x; }\n__kernel"),
        original.replace("outp[i]", "outp[i+1]"),
    ):
        assert changed != original
        assert not opencl_compute.accepts(replace(row, sources=(native, changed)))
    lost = original.replace(", __global float2* outp", "").replace(
        "outp[i] = ((float2)(r, a1));", ""
    )
    assert "omits the final output" in opencl_compute.output_difference(
        native, lost, row.feature
    )
    assert not opencl_compute.output_difference(
        native, lost.replace(helper, "other"), row.feature
    )


def _clobber(code, var):
    assert code.count("outp[i] = ") == 1
    return code.replace("outp[i] = ", f"{var} = 123;\n    outp[i] = ")


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_detects_clobbered_outputs_and_withholds_corrupt_references(catalog):
    cases = []
    for name in _NAMES:
        f = catalog[name]
        for build in (
            (runner.run_output,)
            if name == "sincos"
            else (runner.run_output, runner.run_input)
        ):
            row = build(f, "opencl")
            assert row.outcome == "supported" and execution.executable(row)
            source, translated = row.sources
            cases.append(row)
            for var in ("r", "a2" if name == "remquo" else "a1"):
                broken = _clobber(translated, var)
                cases.append(replace(row, sources=(source, broken)))
                cases.append(replace(row, sources=(_clobber(source, var), broken)))
    rows, used = execution.run(cases, opencl_compute.RUNTIME, workers=1)
    assert used == [opencl_compute.RUNTIME] and len(rows) == 55
    for i in range(0, len(rows), 5):
        assert (
            rows[i].runtime == opencl_compute.RUNTIME and rows[i].outcome == "supported"
        )
        for wrong, invalid in ((rows[i + 1], rows[i + 2]), (rows[i + 3], rows[i + 4])):
            assert wrong.runtime == opencl_compute.RUNTIME and wrong.outcome == "wrong"
            assert invalid.outcome == "supported" and not invalid.runtime
            assert opencl_results.MISMATCH in invalid.unrun


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_compares_the_actual_helper_and_its_private_store(catalog):
    cases = []
    for name, before, after in (
        ("fract", "(*whole) = floor_x;", "(*whole) = 0.0f;"),
        ("frexp", "int shift = 126;", "int shift = 127;"),
        ("lgamma_r", "(*sign_of_gamma) = 1;", "(*sign_of_gamma) = 0;"),
        ("modf", "(*whole) = kept;", "(*whole) = 0.0f;"),
    ):
        row = _roundtrip(catalog[name])
        native, original = row.sources
        assert original.count(before) == 1
        cases.append(replace(row, sources=(native, original.replace(before, after))))
    rows, used = execution.run(cases, opencl_compute.RUNTIME, workers=1)
    assert used == [opencl_compute.RUNTIME] and len(rows) == 4
    for row in rows:
        assert row.outcome == "wrong" and execution.DIVERGED in row.detail
