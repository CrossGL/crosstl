"""A correct low word cannot establish a correct OpenCL long or ulong result."""

import os
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, opencl_compute, opencl_wide, probes, runner
from tools.coverage.features import opencl
from tools.coverage.model import Param, Result, Signature, Type

_CONVERSIONS = {
    f"convert_{kind}{sat}{mode}": kind
    for kind in ("long", "ulong")
    for sat in ("", "_sat")
    for mode in ("", "_rte", "_rtn", "_rtp", "_rtz")
}
_HEADER = (
    "// OpenCL v1.1/1.2/2.0 s6.2.3 - Explicit conversions\n"
    + "".join(
        f"{kind} __ovld __cnfn {name}(float);\n" for name, kind in _CONVERSIONS.items()
    )
    + "// OpenCL v1.1/1.2/2.0 s6.13.3 - Integer Functions\n"
    "long __ovld upsample(int, uint);\n"
)
_FEATURES = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(_HEADER)}


@pytest.mark.parametrize("name", [*_CONVERSIONS, "upsample"])
def test_both_words_are_observable_only_on_the_direct_rows(name):
    f = _FEATURES[name]
    assert opencl_wide.supports(f)
    for language, layout in (("opencl", "uint2* outp"), ("crossgl", "uvec2* outp")):
        source = runner._row_probe(f, language).source
        assert layout in source and "r >> 32" in source
        assert layout not in probes.build(f, language).source
    native = runner._row_probe(f, "opencl").source
    row = Result(f, "input", "supported", sources=(native, native))
    assert opencl_compute.accepts(row)
    assert not opencl_compute.accepts(replace(row, into="spirv"))
    for bad in (
        replace(f, signature=Signature(Type("uint"), (Param(Type("float")),))),
        replace(f, group="other"),
        replace(f, stage="vertex"),
        replace(f, crossgl="other"),
        replace(f, target="other"),
    ):
        assert not opencl_compute.accepts(replace(row, feature=bad))
    for bad in (
        native.replace("uint2*", "uint*"),
        native.replace("uint2*", "uint4*"),
        native.replace("outp[i]", "outp[i + 1]"),
    ):
        assert bad != native
        assert not opencl_compute.accepts(replace(row, sources=(native, bad)))
        assert not opencl_compute.accepts(replace(row, sources=(bad, bad)))
    wider = native.replace("uint2*", "uint4*")
    assert not opencl_compute.output_difference(native, native, f)
    assert not opencl_compute.output_difference(native, wider)
    assert "4 words instead of two words" in opencl_compute.output_difference(
        native, wider, f
    )


@pytest.mark.parametrize("name", _CONVERSIONS)
def test_conversions_cover_rounding_and_the_high_word_in_the_specified_domain(name):
    data = opencl_compute._input(name, "explicit-conversions", "fin")
    original = data.copy()
    words = opencl_wide.prepare(name, [data])
    np.testing.assert_array_equal(data[24:], original[24:])
    assert words.dtype == np.uint32 and words.size == 2 * len(data)
    assert execution._UNWRITTEN not in words
    unsigned = name.startswith("convert_u")
    bound = 1 << (64 if unsigned else 63)
    lower = 0 if unsigned else -bound
    if "_sat" not in name:
        assert all(lower <= float(x) < bound for x in data)
    else:
        assert np.isnan(data).any() and np.isinf(data).any()
    by_input = {
        float(x): int(a) | (int(b) << 32)
        for x, (a, b) in zip(data, words.reshape(-1, 2))
    }
    assert by_input[1 << 32] == 1 << 32
    assert by_input[(1 << 32) + 512] == (1 << 32) + 512
    assert by_input[1.5] == (2 if name.endswith(("_rte", "_rtp")) else 1)
    assert by_input[2.5] == (3 if name.endswith("_rtp") else 2)
    if not unsigned:
        assert by_input[-(1 << 32)] == 0xFFFFFFFF00000000
        assert by_input[lower] == 1 << 63
    if "_sat" in name:
        assert by_input[bound] == bound - 1
        assert by_input[float("-inf")] == (0 if unsigned else 1 << 63)


def test_upsample_keeps_the_low_unsigned_and_high_signed_inputs_in_order():
    hi = opencl_compute._input("upsample", "integer", "iin")
    lo = opencl_compute._input("upsample", "integer", "uin")
    words = opencl_wide.prepare("upsample", [hi, lo])
    assert hi.min() == -(1 << 31) and hi.max() == (1 << 31) - 1
    assert np.array_equal(words[::2], lo)
    assert np.array_equal(words[1::2].view(np.int32), hi)
    assert execution._UNWRITTEN not in words


@pytest.mark.parametrize(
    "name", ("convert_long_sat_rte", "convert_ulong_rtp", "upsample")
)
def test_unknown_helpers_and_new_storage_are_not_dispatched(name):
    f = _FEATURES[name]
    native = runner._row_probe(f, "opencl").source
    hub = runner.translate(native, ".cl", "cgl", "opencl")
    source = runner.translate(hub, ".cgl", "opencl", "cgl")
    row = Result(f, "input", "supported", sources=(native, source))
    assert opencl_compute.accepts(row)
    for bad in (
        source.replace("cl_" + name, "other"),
        source.replace("return ", "return x[0] + ", 1),
        source.replace("return ", "return unknown(x) + ", 1),
        source.replace("return ", "while (x) {} return ", 1),
        source.replace("__kernel", "#define x 0\n__kernel"),
    ):
        assert bad != source
        assert not opencl_compute.accepts(replace(row, sources=(native, bad)))


def _flip_high(source):
    assert source.count("outp[i] = ") == 1
    kind = "ulong" if "ulong r =" in source else "long"
    return source.replace("outp[i] = ", f"r ^= (({kind})1 << 40);\n    outp[i] = ")


def test_only_a_single_narrow_store_is_proven_incompatible():
    f = _FEATURES["upsample"]
    native = runner._row_probe(f, "opencl").source
    narrow = probes.build(f, "opencl").source
    assert "stores one scalar word" in opencl_compute.output_difference(
        native, narrow, f
    )
    assert not opencl_compute.output_difference(native, narrow)
    for other in (
        narrow.replace("outp[i]", "outp[2 * i]"),
        narrow.replace("outp[i]", "outp[2 * i + 1] = 1;\n    outp[i]"),
        narrow.replace("outp[i]", "if (i) outp[i]"),
        narrow.replace("int* outp", "long* outp"),
    ):
        assert narrow != other
        assert not opencl_compute.output_difference(native, other, f)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_observes_a_high_bit_change_and_distrusts_a_corrupt_reference():
    cases = []
    for name in ("convert_long_sat_rte", "convert_ulong_rtp", "upsample"):
        for build in (runner.run_input, runner.run_output):
            row = build(_FEATURES[name], "opencl")
            assert row.outcome == "supported" and execution.executable(row)
            native, translated = row.sources
            cases.append(row)
            cases.append(replace(row, sources=(native, _flip_high(translated))))
            cases.append(
                replace(row, sources=(_flip_high(native), _flip_high(translated)))
            )
    results, used = execution.run(cases, opencl_compute.RUNTIME, workers=1)
    assert used == [opencl_compute.RUNTIME] and len(results) == len(cases)
    for ok, wrong, missing in zip(results[::3], results[1::3], results[2::3]):
        assert ok.outcome == "supported" and ok.runtime == opencl_compute.RUNTIME
        assert wrong.outcome == "wrong" and wrong.runtime == opencl_compute.RUNTIME
        assert "word 1," in wrong.detail
        assert missing.outcome == "supported" and not missing.runtime
        assert (
            opencl_wide.MISMATCH in missing.unrun and "Native word 1 " in missing.unrun
        )
