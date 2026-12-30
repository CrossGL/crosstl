"""Indexed fragment builtins must identify actual framebuffers and viewports."""

from contextlib import ExitStack
from dataclasses import replace

import pytest

from tests.coverage.test_gles_fragments import _row
from tests.coverage.test_gles_images import _run
from tools.coverage import execution, gles_compute, gles_fragments, gles_views


@pytest.mark.parametrize("name", sorted(gles_views.PROBES))
def test_require_the_declared_graphics_stage_and_profile(name):
    row = _row(name)
    native, translated = row.sources
    for change in (
        dict(spelling="unknown"),
        dict(extension="GL_EXT_other"),
        dict(crossgl="no_such_builtin"),
    ):
        assert not execution.executable(
            replace(row, feature=replace(row.feature, **change))
        )
    other = native.replace("#version 320 es", "#version 300 es")
    assert other != native
    assert not execution.executable(replace(row, sources=(other, translated)))


def test_missing_extension_prevents_the_draw():
    class Context:
        @staticmethod
        def glGetString(_):
            return b"GL_OVR_multiview GL_OES_viewport_array_other"

    with ExitStack() as stack:
        for name in ("view-index", "viewport-index"):
            with pytest.raises(RuntimeError, match="unavailable"):
                gles_views.prepare(Context(), stack, name)


def test_each_draw_must_return_the_actual_index():
    rows = []
    for name, builtin in (
        ("layer", "gl_Layer"),
        ("viewport-index", "gl_ViewportIndex"),
        ("view-index", "gl_ViewID_OVR"),
    ):
        for direction in ("input", "output"):
            row = _row(name, direction)
            native, target = row.sources
            token = "CROSSGL_VIEW_INDEX" if name == "view-index" else builtin
            # A fixed value might match a single viewport or the first view.
            before = (
                f"uint({token})" if f"uint({token})" in target else f"float({token})"
            )
            bad = target.replace(before, "1u" if before.startswith("uint") else "1.0")
            broken = native.replace(f"float({builtin})", "1.0")
            assert bad != target and broken != native
            rows.extend(
                [
                    row,
                    replace(row, sources=(native, bad)),
                    replace(row, sources=(broken, target)),
                ]
            )
    results = _run(rows)
    assert len(results) == len(rows)
    for ok, wrong, failed in zip(results[::3], results[1::3], results[2::3]):
        assert ok.runtime == gles_compute.RUNTIME and ok.outcome == "supported", ok
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail, wrong
        assert (
            not failed.runtime and gles_fragments.NATIVE_MISMATCH in failed.unrun
        ), failed


def test_check_every_slice_and_the_narrow_viewport(monkeypatch):
    np = pytest.importorskip("numpy")
    clear = gles_fragments._CLEAR
    for name in ("layer", "view-index"):
        row = _row(name)
        pixels = gles_fragments._expected(name)
        assert pixels.shape == (2, 4, 6, 6, 4)
        assert np.all(pixels[:, (0, 3)] == clear)
        if name == "layer":
            assert np.all(pixels[0, 2] == clear) and np.all(pixels[1, 1] == clear)
            assert np.all(pixels[0, 1, 1:-1, 1:-1, 2] == 1)
            assert np.all(pixels[1, 2, 1:-1, 1:-1, 2] == 2)
        else:
            for view in (0, 1):
                assert np.all(pixels[:, 1 + view, 1:-1, 1:-1, 2] == view)
        damaged = pixels.copy()
        damaged[-1, -1, -1, -1, -1] = 0
        reads = iter((pixels, damaged))
        monkeypatch.setattr(gles_fragments, "_read", lambda *_: next(reads))
        assert "wrong" in gles_fragments.compare(row.sources, name, object())
    viewport = gles_fragments._expected("viewport-index")
    assert np.all(viewport[1, 0, :, (1, 4)] == clear)
    assert np.all(viewport[1, 0, 1:-1, 2:4, 2] == 2)
    assert np.all(viewport[1, 0, 1:-1, 2:4, 0] == (0.25, 0.75))
