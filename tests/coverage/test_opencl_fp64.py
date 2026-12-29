"""Direct, full-width OpenCL C bit casts and float-to-double conversions."""

import os
import struct
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tools.coverage import (
    entries,
    execution,
    opencl_compute,
    opencl_fp64,
    probes,
    runner,
    validators,
)
from tools.coverage.features import opencl
from tools.coverage.model import Result

_CASTS = "double long ulong size_t intptr_t uintptr_t ptrdiff_t".split()
_MACROS = "\n".join(
    f"#define as_{kind}(x) __builtin_astype((x), {kind})" for kind in _CASTS
)
_CONVERT = [
    "convert_double" + suffix for suffix in ("", "_rte", "_rtn", "_rtp", "_rtz")
]
_HEADER = "// OpenCL v1.1/1.2/2.0 s6.2.3 - Explicit conversions\n" + "".join(
    f"double __ovld __cnfn {name}(float);\n" for name in _CONVERT
)
_FEATURES = {
    f.name: opencl.counterpart(f, set())
    for f in opencl.compiler(_MACROS, "", "") + opencl.parse(_HEADER)
}
_NAMES = ["as_" + kind for kind in _CASTS] + _CONVERT


@pytest.mark.parametrize("name", _NAMES)
def test_only_the_matching_direct_rows_keep_binary64_storage(name):
    f = _FEATURES[name]
    assert opencl_fp64.supports(f)
    native = runner._row_probe(f, "opencl")
    hub = runner._row_probe(f, "crossgl")
    assert native.reads == hub.reads and native.reads
    for probe in (native, hub):
        assert "outp[i] = r;" in probe.source
        assert "outp[i] = r;" not in probes.build(f, probe.language).source
    imported = runner.translate(native.source, ".cl", "cgl", "opencl")
    translated = runner.translate(imported, ".cgl", "opencl", "cgl")
    row = Result(f, "input", "supported", sources=(native.source, translated))
    assert opencl_compute.accepts(row)
    assert not opencl_compute.accepts(replace(row, into="spirv"))
    assert not opencl_compute.accepts(replace(row, reference="opencl"))
    for key, value in (
        ("signature", None),
        ("group", "unknown"),
        ("crossgl", "other"),
        ("stage", "vertex"),
        ("target", "other"),
        ("category", "operator"),
    ):
        assert not opencl_compute.accepts(
            replace(row, feature=replace(f, **{key: value}))
        )
    lost = translated.replace("outp[i] = r;", "")
    assert lost != translated and opencl_compute.accepts(
        replace(row, sources=(native.source, lost))
    )
    empty = native.source.replace("outp[i] = r;", "")
    assert not opencl_compute.accepts(replace(row, sources=(empty, translated)))
    for before, after in (
        ("* outp", "2* outp"),
        ("in[(i + 0u)]", "in[(i + 1u)]"),
        ("outp[i]", "outp[i++]"),
        ("outp[i]", "i += 1; outp[i]"),
        ("outp[i]", "barrier(0); outp[i]"),
        ("cl_khr_fp64", "cl_khr_fp16"),
        ("__kernel", "#define i 0\n__kernel"),
    ):
        altered = translated.replace(before, after)
        assert altered != translated
        assert not opencl_compute.accepts(
            replace(row, sources=(native.source, altered))
        )


def test_the_round_trip_helper_can_only_use_private_values():
    f = _FEATURES["as_long"]
    native = runner._row_probe(f, "opencl").source
    hub = runner.translate(native, ".cl", "cgl", "opencl")
    source = runner.translate(hub, ".cgl", "opencl", "cgl")
    for injection in ("other[0] + ", "atomic_inc(&v) + ", "helper() + "):
        bad = source.replace("return ", "return " + injection)
        assert bad != source
        assert not opencl_compute.accepts(
            Result(f, "input", "supported", sources=(native, bad))
        )


@pytest.mark.parametrize("name", _NAMES)
def test_both_words_of_each_finite_reference_are_checked(name):
    (data,), words = opencl_fp64.prepare(name)
    assert len(words) == execution.THREADS * 2
    assert words.dtype == np.uint32 and execution._UNWRITTEN not in words
    width = data.dtype.itemsize
    assert width == (4 if name in _CONVERT else 8)
    for i, value in enumerate(data[: execution.THREADS]):
        expected = struct.pack("=d", value) if width == 4 else value.tobytes()
        assert expected == words[2 * i : 2 * i + 2].tobytes()
    assert np.isfinite(words.view(np.float64)).all()
    assert words[:4].tolist() == [0, 0, 0, 0x80000000]
    if name == "as_double":
        assert set(range(16)) <= set(data[: execution.THREADS])
    if width == 8:
        assert 0x3FF0000000000001 in words.view(np.uint64)


def test_unsupported_device_does_not_enter_the_dispatch(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyopencl", SimpleNamespace())
    monkeypatch.setattr(
        opencl_compute, "_dispatch", lambda *args: pytest.fail("dispatched")
    )
    device = dict(
        address_bits=64,
        endian_little=True,
        double_fp_config=63,
        extensions="cl_khr_fp64",
    )
    assert opencl_fp64.available(SimpleNamespace(**device)) == (
        sys.byteorder == "little"
    )
    for absent in (
        dict(address_bits=32),
        dict(endian_little=False),
        dict(double_fp_config=0),
        dict(extensions="cl_khr_fp64_extra"),
    ):
        queue = SimpleNamespace(device=SimpleNamespace(**(device | absent)))
        assert not opencl_fp64.available(queue.device)
        verdict = opencl_compute._compare(
            queue, "as_double", "as-type", ("a", "b"), lambda: pytest.fail("started")
        )
        assert verdict == {"unrun": opencl_fp64.UNAVAILABLE}


def test_unrecognised_output_layouts_are_not_evidence_of_narrowing():
    f = _FEATURES["convert_double"]
    native = runner._row_probe(f, "opencl").source
    narrow = native.replace("double* outp", "float* outp")
    assert "one scalar word" in opencl_compute.output_difference(native, narrow, f)
    for source in (
        native,
        narrow.replace("float* outp", "float2* outp"),
        narrow.replace("outp[i]", "outp[i + 1]"),
        narrow.replace("outp[i]", "((__global double*)outp)[i]"),
        narrow.replace("outp[i]", "if (i < 5u) outp[i]"),
        narrow.replace("outp[i]", "i *= 2u; outp[i]"),
        narrow.replace("__kernel", "#define float double\n__kernel"),
        narrow.replace("1, 1, 1", "2, 1, 1"),
        narrow.replace("float* fin", "double* fin"),
    ):
        assert not opencl_compute.output_difference(native, source, f)
    assert not opencl_compute.output_difference(narrow, narrow, f)


@pytest.mark.parametrize("loss", ["narrow", "omitted", "readonly"])
def test_clang_can_accept_lost_binary64_outputs_in_both_directions(monkeypatch, loss):
    if not validators.available("opencl"):
        pytest.skip("requires clang")
    f = _FEATURES["convert_double"]
    translate = runner.translate

    def changed(text, suffix, target, backend):
        source = translate(text, suffix, target, backend)
        if target != "opencl":
            return source
        if loss == "narrow":
            return source.replace("double* outp", "float* outp")
        replacement = "" if loss == "omitted" else ", __global const double* outp"
        return source.replace("outp[i] = r;", "").replace(
            ", __global double* outp", replacement
        )

    monkeypatch.setattr(runner, "translate", changed)
    for build in (runner.run_input, runner.run_output):
        row = build(f, "opencl")
        assert row.outcome == "wrong" and entries.OUTPUT in row.detail
        assert not row.runtime and not row.sources


def _flip(source, f, high):
    mask = "0x100000000" if high else "1"
    store = (
        f"as_double(as_ulong(r) ^ {mask}UL)"
        if f.signature.result.scalar == "double"
        else f"r ^ {mask}L"
    )
    altered = source.replace("outp[i] = r;", f"outp[i] = {store};")
    assert altered != source
    return altered


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_device_translation_compares_both_words_and_requires_the_native_reference():
    device = opencl_compute._device().device
    cases = []
    for name in _NAMES:
        f = _FEATURES[name]
        for build in (runner.run_input, runner.run_output):
            row = build(f, "opencl")
            assert row.outcome == "supported" and execution.executable(row)
            native, generated = row.sources
            bad = _flip(generated, f, row.direction == "input")
            reference = _flip(native, f, True)
            cases.extend(
                (
                    row,
                    replace(row, sources=(native, bad)),
                    replace(row, sources=(reference, bad)),
                )
            )
    rows, used = execution.run(cases, opencl_compute.RUNTIME, workers=1)
    assert len(rows) == len(cases)
    if not opencl_fp64.available(device):
        assert not used and all(
            not r.runtime and opencl_fp64.UNAVAILABLE in r.unrun for r in rows
        )
        return
    assert used == [opencl_compute.RUNTIME]
    for good, wrong, missing in zip(rows[::3], rows[1::3], rows[2::3]):
        assert good.runtime == opencl_compute.RUNTIME and good.outcome == "supported"
        assert wrong.runtime == opencl_compute.RUNTIME and wrong.outcome == "wrong"
        assert "output words differ" in wrong.detail
        assert missing.outcome == "supported" and not missing.runtime
        assert opencl_fp64.MISMATCH in missing.unrun
