"""ES device checks for comparison and floating-point classification masks."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, float_predicates, gles_compute, probes
from tools.coverage.model import Feature, Param, Result, Signature, Type


def _row(name):
    unary = name in ("isnan", "isinf")
    group = "common-functions" if unary else "vector-relational-functions"
    vector = Param(Type("float", (3,)))
    signature = Signature(Type("bool", (3,)), (vector,) if unary else (vector, vector))
    feature = Feature("gles", "function", name, signature, group, name)
    source = probes.build(feature, "gles").source
    return Result(feature, "input", "supported", sources=(source, source))


@pytest.mark.parametrize(
    "name",
    [
        "equal",
        "notEqual",
        "lessThan",
        "greaterThan",
        "lessThanEqual",
        "greaterThanEqual",
        "isnan",
        "isinf",
    ],
)
def test_device_and_pair_share_the_mask_contract(name):
    row = _row(name)
    assert gles_compute.accepts(row)
    assert "outp[i + 128u]" in row.sources[0]
    values = execution.inputs("fin")
    source = values.copy()
    expected = float_predicates.es_words(name, values, execution.THREADS)
    pair = replace(row, direction="pair", into="glsl")
    via_vulkan = float_predicates.prepare(
        pair, "vulkan-lavapipe", ("fin",), (source,), execution.THREADS
    )
    assert expected.shape == (3 * execution.THREADS,)
    np.testing.assert_array_equal(values.view(np.uint32), source.view(np.uint32))
    np.testing.assert_array_equal(expected, via_vulkan)
    assert not gles_compute.accepts(pair)
    other = replace(row.feature, group="other")
    assert not gles_compute.accepts(replace(row, feature=other))
    short = execution.inputs("fin")[: execution.THREADS]
    assert float_predicates.es_words(name, short, execution.THREADS) is None


def test_es_masks_require_scalar_int_storage_and_float_inputs():
    row = _row("isnan")
    source = row.sources[0]
    for old, new in (
        ("int outp", "ivec3 outp"),
        ("float fin", "float other"),
        ("float fin", "int fin"),
    ):
        altered = source.replace(old, new)
        assert altered != source
        assert not gles_compute.accepts(replace(row, sources=(altered, altered)))


def test_es_masks_need_a_good_native_reference_and_all_components(monkeypatch):
    pytest.importorskip("moderngl")
    from tests.coverage.test_linking import _context

    if not _context("opengles"):
        pytest.skip("EGL cannot make an OpenGL ES context here")
    monkeypatch.delenv(execution.executed.EXECUTIONS, raising=False)
    cases = []
    for name, old, new in (
        ("isinf", "r.z ?", "!r.z ?"),
        ("lessThan", "lessThan(", "lessThanEqual("),
    ):
        row = _row(name)
        source = row.sources[0]
        altered = source.replace(old, new)
        assert source != altered
        cases.extend(
            [
                row,
                replace(row, sources=(source, altered)),
                replace(row, sources=(altered, altered)),
            ]
        )
    results, used = execution.run(cases, gles_compute.RUNTIME, workers=1)
    assert used == [gles_compute.RUNTIME] and len(results) == 6
    for valid, wrong, invalid in zip(results[::3], results[1::3], results[2::3]):
        assert valid.runtime == wrong.runtime == invalid.linked == gles_compute.RUNTIME
        assert valid.outcome == "supported" and wrong.outcome == "wrong"
        assert not invalid.runtime and "native classification at lane" in invalid.unrun
