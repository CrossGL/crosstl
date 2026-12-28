"""Match all samples, varying locations, masks and untouched borders."""

import re
from dataclasses import replace

import pytest

from tests.coverage.test_gles_fragments import _row
from tests.coverage.test_gles_images import _run
from tools.coverage import execution, gles_compute, gles_fragments

_POSITIONS = ((0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875))


def test_sample_positions_are_observations_and_must_distinguish_input_mask_bits():
    pytest.importorskip("numpy")
    for missing in (
        None,
        _POSITIONS[:3],
        ((float("nan"), 0.5), *_POSITIONS[1:]),
        ((0, 1), *_POSITIONS[1:]),
        (_POSITIONS[1], *_POSITIONS[1:]),
    ):
        with pytest.raises(RuntimeError, match="positions"):
            gles_fragments._expected("sample-interpolation", missing)
    with pytest.raises(RuntimeError, match="coverage edge"):
        gles_fragments._expected("sample-mask-input", ((0.5, 0.125), *_POSITIONS[1:]))
    with pytest.raises(RuntimeError, match="both sample mask values"):
        gles_fragments._expected(
            "sample-mask-input", tuple((i / 16, 0.0625) for i in range(4))
        )


def test_sample_index_values_and_the_two_sides_of_a_partial_pixel():
    np = pytest.importorskip("numpy")
    ids = gles_fragments._expected("sample-index", _POSITIONS)
    assert ids.shape == (2, 4, 6, 6, 4)
    assert np.array_equal(ids[0, :, 2, 2, 2], (0, 1, 2, 3))
    uv = gles_fragments._expected("sample-interpolation", _POSITIONS)
    assert np.array_equal(uv[0, :, 1, 1, :2], np.array(_POSITIONS) / 4)
    mask = gles_fragments._expected("sample-mask", _POSITIONS)
    assert np.all(mask[:, :, 0] == gles_fragments._CLEAR)
    assert np.all(mask[:, 1:] == gles_fragments._CLEAR)
    assert np.array_equal(mask[0, 0, 1, 1], (0.125, 0.125, 0, 1))
    incoming = gles_fragments._expected("sample-mask-input", _POSITIONS)
    assert np.array_equal(incoming[0, :, 1, 4, 2], (1, -6, -6, -6))
    assert np.array_equal(incoming[1, :, 1, 4, 2], (-6, -6, -6, 0))


def test_incorrect_indices_masks_and_pixel_center_interpolation_are_detected():
    rows = []
    for name, before, after in (
        ("sample-index", r"gl_SampleID", "0"),
        ("sample-mask", r"gl_SampleMask\[0\] = [^;]+;", "gl_SampleMask[0] = 2;"),
        ("sample-mask-input", r"gl_SampleMaskIn\[0\]", "1"),
        ("sample-interpolation", r"sample in", "in"),
    ):
        for direction in ("input", "output"):
            row = _row(name, direction)
            native, target = row.sources
            altered = re.sub(before, after, target)
            broken = re.sub(before, after, native)
            assert altered != target and broken != native
            rows.extend(
                (
                    row,
                    replace(row, sources=(native, altered)),
                    replace(row, sources=(broken, target)),
                )
            )
    results = _run(rows)
    assert len(results) == len(rows)
    for ok, bad, failed in zip(results[::3], results[1::3], results[2::3]):
        assert ok.outcome == "supported" and ok.runtime == gles_compute.RUNTIME, ok
        assert bad.outcome == "wrong" and execution.DIVERGED in bad.detail, bad
        assert "sample " in bad.detail
        assert (
            not failed.runtime and gles_fragments.NATIVE_MISMATCH in failed.unrun
        ), failed
