"""Exercise the independent scalar checks on direct compute and raster hosts."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import (
    execution,
    gles_compute,
    gles_from_opencl,
    opencl_compute,
    probes,
    scalar_operators,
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


@pytest.mark.parametrize(
    "old,new",
    [("float fin", "int fin"), ("int iin", "uint iin"), ("float outp", "int outp")],
)
@pytest.mark.parametrize(
    "name",
    [
        "bool-vector-logic",
        "bool-vector-conversion",
        "vector-comparison",
        "vector-conversion",
        "vector-truncation",
    ],
)
def test_boolean_logic_needs_both_typed_inputs_and_the_float_result(name, old, new):
    row = _row("gles", name)
    assert gles_compute.accepts(row)
    altered = row.sources[0].replace(old, new)
    assert altered != row.sources[0]
    assert not gles_compute.accepts(replace(row, sources=(altered, altered)))


@pytest.mark.parametrize("name", sorted(scalar_operators.INPUTS))
def test_compute_hosts_check_the_entire_native_result(name):
    feature = construct_feature("gles", name)
    inputs = tuple(
        execution.direct_inputs(name, key) for key in scalar_operators.INPUTS[name]
    )
    for values, key in zip(inputs, scalar_operators.INPUTS[name]):
        np.testing.assert_array_equal(values, execution.probe_inputs(feature, key))
    samples = inputs if len(inputs) > 1 else inputs[0]
    size = execution.THREADS
    expected = scalar_operators.expected(name, samples, size)
    assert not scalar_operators.mismatch(name, samples, expected, size)
    assert "storage" in scalar_operators.mismatch(name, samples, expected[:-1], size)
    for index in (0, 3, size - 1):
        wrong = expected.copy()
        wrong[index] ^= np.uint32(1)
        detail = scalar_operators.mismatch(name, samples, wrong, size)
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
    words = scalar_operators.expected(name, samples, 16)
    np.testing.assert_array_equal(
        words.view(np.float32), webgl.scalar_results("operator")[name][::4]
    )
    (inputs,), _ = gles_from_opencl._inputs(("iin",), name)
    assert inputs[3] == samples[3]
    np.testing.assert_array_equal(
        scalar_operators.expected(name, inputs, execution.THREADS),
        np.resize(words, execution.THREADS),
    )


@pytest.mark.parametrize(
    "old,new",
    [
        ("float* fin", "int* fin"),
        ("int* iin", "uint* iin"),
        ("float* outp", "int* outp"),
    ],
)
@pytest.mark.parametrize(
    "name", ["vector-comparison", "vector-conversion", "vector-truncation"]
)
def test_opencl_vector_comparison_needs_both_typed_inputs(name, old, new):
    row = _row("opencl", name)
    assert opencl_compute.accepts(row)
    altered = row.sources[0].replace(old, new)
    assert altered != row.sources[0]
    assert not opencl_compute.accepts(replace(row, sources=(altered, altered)))


def _check_vector_comparison(monkeypatch, language, host):
    changes = [
        ("float r =", "eq.x = eq.y; float r =", 59),
        ("float r =", "eq = eq.yx; float r =", 59),
        ("all(eq)", "any(eq)", 59),
        ("all(eq)", "false", 5),
    ]
    _check_vectors(
        monkeypatch,
        language,
        host,
        "vector-comparison",
        "floating vector comparisons",
        changes,
    )


def _check_vector_truncation(monkeypatch, language, host):
    changes = [
        ("float r =", "b.x += 1.0; float r =", 64),
        ("float r =", "b.y = 0.0; float r =", 64),
        ("float r =", "j.x += 16; j.y -= 1; float r =", 64),
        ("float r =", "c.x += 32.0; c.y -= 1.0; float r =", 64),
    ]
    _check_vectors(
        monkeypatch,
        language,
        host,
        "vector-truncation",
        "truncated vector components",
        changes,
    )


def _check_vector_conversion(monkeypatch, language, host):
    shift = "uint2 h =" if language == "opencl" else "uvec2 h ="
    changes = [
        (shift, "u.x ^= 1u; " + shift, 64),
        (shift, "u.y ^= 1u; " + shift, 64),
        ("float r =", "h.x ^= 1u; float r =", 64),
        ("float r =", "u = u.yx; float r =", 64),
    ]
    _check_vectors(
        monkeypatch,
        language,
        host,
        "vector-conversion",
        "numeric vector conversions",
        changes,
    )


def _check_vectors(monkeypatch, language, host, name, rule, changes):
    monkeypatch.delenv(execution.executed.EXECUTIONS, raising=False)
    row = _row(language, name)
    source = row.sources[0]
    rows = [row]
    for old, new, _ in changes:
        assert source.count(old) == 1
        bad = source.replace(old, new)
        rows.extend(
            replace(row, sources=programs)
            for programs in ((source, bad), (bad, source), (bad, bad))
        )
    results, used = execution.run(rows, host.RUNTIME, workers=1)
    assert used == [host.RUNTIME] and len(results) == len(rows)
    assert results[0].runtime == host.RUNTIME and results[0].outcome == "supported"
    for i, (_, _, different) in enumerate(changes):
        wrong, bad_native, both = results[1 + 3 * i : 4 + 3 * i]
        assert wrong.runtime == host.RUNTIME and wrong.outcome == "wrong"
        assert f"\n{different} output words differ." in wrong.detail
        for withheld in (bad_native, both):
            assert not withheld.runtime and withheld.outcome == "supported"
            assert f"native {name} wrote" in withheld.unrun
            assert rule in withheld.unrun


def test_es_vector_comparison_detects_swapped_components(monkeypatch):
    pytest.importorskip("moderngl")
    from .test_linking import _context

    if not _context("opengles"):
        pytest.skip("requires an OpenGL ES context")
    _check_vector_comparison(monkeypatch, "gles", gles_compute)


def test_es_vector_truncation_detects_changes_hidden_by_the_sum(monkeypatch):
    pytest.importorskip("moderngl")
    from .test_linking import _context

    if not _context("opengles"):
        pytest.skip("requires an OpenGL ES context")
    _check_vector_truncation(monkeypatch, "gles", gles_compute)


def test_es_vector_conversion_checks_the_entire_unsigned_result(monkeypatch):
    pytest.importorskip("moderngl")
    from .test_linking import _context

    if not _context("opengles"):
        pytest.skip("requires an OpenGL ES context")
    _check_vector_conversion(monkeypatch, "gles", gles_compute)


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
