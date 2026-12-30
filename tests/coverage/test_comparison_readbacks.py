"""Exercise the independent scalar checks on direct compute and raster hosts."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import (
    comparison_masks,
    execution,
    gles_compute,
    gles_from_opencl,
    opencl_compute,
    probes,
    webgl,
    webgl_pair_draw,
)
from tools.coverage.model import Result

from .construct_grammar import construct_feature


def _row(language, name="unsigned-comparison"):
    feature = construct_feature(language, name)
    source = probes.build(feature, language).source
    return Result(feature, "output", "supported", sources=(source, source))


@pytest.mark.parametrize(
    "language,host,old,new",
    [
        ("opencl", opencl_compute, "int* iin", "uint* iin"),
        ("opencl", opencl_compute, "float* outp", "int* outp"),
        ("gles", gles_compute, "int iin", "uint iin"),
        ("gles", gles_compute, "float outp", "int outp"),
    ],
)
def test_direct_comparisons_require_the_normal_signed_input_and_float_result(
    language, host, old, new
):
    row = _row(language)
    assert host.accepts(row)
    changed = row.sources[0].replace(old, new)
    assert changed != row.sources[0]
    assert not host.accepts(replace(row, sources=(changed, changed)))
    assert not host.accepts(
        replace(row, feature=replace(row.feature, category="function"))
    )


@pytest.mark.parametrize("name", sorted(comparison_masks.NAMES))
def test_compute_hosts_check_the_entire_native_result(name):
    samples = execution.direct_inputs(name, "iin")
    feature = construct_feature("gles", name)
    np.testing.assert_array_equal(samples, execution.probe_inputs(feature, "iin"))
    size = execution.THREADS
    expected = comparison_masks.expected(name, samples, size)
    assert not comparison_masks.mismatch(name, samples, expected, size)
    assert "storage" in comparison_masks.mismatch(name, samples, expected[:-1], size)
    for index in (0, 3, size - 1):
        wrong = expected.copy()
        wrong[index] ^= np.uint32(1)
        detail = comparison_masks.mismatch(name, samples, wrong, size)
        assert "its native probe diverged from the expected output" in detail
        assert f"word {index}," in detail


def test_the_unsigned_tie_keeps_every_original_mask_on_the_input_ramps():
    name = "unsigned-comparison"
    feature = construct_feature("webgl", name)
    ramp = webgl._samples(feature)["iin"]
    samples = [index if row is None else row[0] for index, row in enumerate(ramp)]
    assert len(samples) == 16 and samples[3] - 8 == -(1 << 31)
    assert all(v == i for i, v in enumerate(samples) if i != 3)
    for k, value in enumerate(samples):
        original = webgl_pair_draw._uniforms(["iin"], None, k, name)
        upload = webgl_pair_draw._uniforms(["iin"], {"iin": ramp}, k, name)
        assert np.frombuffer(upload, dtype=np.int32)[0] == value
        assert upload[4:] == original[4:]
    words = comparison_masks.expected(name, samples, 16)
    np.testing.assert_array_equal(
        words.view(np.float32), webgl.scalar_results("operator")[name][::4]
    )
    (inputs,), _ = gles_from_opencl._inputs(("iin",), name)
    assert inputs[3] == samples[3]
    np.testing.assert_array_equal(
        comparison_masks.expected(name, inputs, execution.THREADS),
        np.resize(words, execution.THREADS),
    )


def test_es_high_bit_tie_detects_an_exclusive_comparison(monkeypatch):
    pytest.importorskip("moderngl")
    from .test_linking import _context

    if not _context("opengles"):
        pytest.skip("requires an OpenGL ES context")
    _check_high_bit_tie(monkeypatch, "gles", gles_compute)


def _check_high_bit_tie(monkeypatch, language, host):
    monkeypatch.delenv(execution.executed.EXECUTIONS, raising=False)
    row = _row(language)
    source = row.sources[0]
    wrong = source.replace("a >= 2147483648u", "a > 2147483648u")
    assert source != wrong
    rows = [
        replace(row, sources=(native, shader))
        for native in (source, wrong)
        for shader in (source, wrong)
    ]
    checked, used = execution.run(rows, host.RUNTIME, workers=1)
    assert used == [host.RUNTIME]
    good, changed, native_only, both = checked
    assert good.runtime == changed.runtime == host.RUNTIME
    assert good.outcome == "supported" and changed.outcome == "wrong"
    for row in (native_only, both):
        assert not row.runtime and row.outcome == "supported"
        assert "word 3," in row.unrun and "comparison mask" in row.unrun
