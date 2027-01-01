"""Require an active two-view target before comparing fragment values."""

import ctypes

import pytest

from tools.coverage import execution, webgl, webgl_pair_draw, webgl_pairs, webgl_views
from tools.coverage.model import Feature, Result


@pytest.mark.parametrize("target", ["gles", "glsl"])
def test_view_index_requires_independent_two_view_results(target):
    row = Result(
        Feature("webgl", "graphics", "view-index", None, stage="fragment"),
        "pair",
        "supported",
        into=target,
        sources=(
            "#version 300 es\n",
            "#version 300 es\n" if target == "gles" else "#version 330 core\n",
        ),
    )
    assert webgl_pairs.accepts(row)
    values = list(webgl._pixels("view-index"))
    native = {"values": values}
    translated = {"values": values, "multiview": True}
    device = webgl_pairs.device(target)

    def judge(first=native, second=translated):
        return webgl._judge(row, "Chromium and Mesa", [first, second], device=device)

    passed = judge()
    assert passed.runtime == device and passed.outcome == "supported"
    (disabled,), used = execution.run([passed], "none")
    assert not disabled.runtime and not used
    assert not judge(second=native).runtime
    assert not judge(second=dict(translated, multiview=1)).runtime
    for broken in ({"values": values[:64]}, {"unrun": "no multiview layer readback"}):
        assert not judge(first=broken).runtime
        assert not judge(second=dict(broken, multiview=True)).runtime


@pytest.mark.parametrize("api", ["opengles", "opengl"])
def test_check_multiview_capabilities_before_linking(api):
    es = api == "opengles"
    extensions = [b"GL_OVR_multiview", b"GL_OVR_multiview2"]
    count = 2

    class Driver:
        def glGetString(self, key):
            return b"OpenGL ES 3.2" if es else b"4.6"

        def _gl(self, name, *args):
            if name == "glGetStringi":
                return lambda key, i: extensions[i]
            assert name == "glGetIntegerv"

            def integer(key, output):
                ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = {
                    0x821D: len(extensions),
                    0x9631: count,
                }[key]

            return integer

    driver = Driver()
    assert not webgl_views.unavailable(driver._gl)
    job = {
        "feature": "view-index",
        "webgl_pair": webgl_pair_draw._version(es, "view-index"),
    }
    count = 1
    assert (
        "two views" in webgl_pair_draw.draw(driver, api, api + "-llvmpipe", job)[
            "unrun"
        ]
    )
    count = 2
    extensions[1] = b"GL_OVR_multiview2_extra"
    assert (
        "GL_OVR_multiview2 is unavailable"
        == webgl_pair_draw.draw(driver, api, api + "-llvmpipe", job)["unrun"]
    )


@pytest.mark.parametrize(
    "count,base,eligible", [(2, 1, True), (1, 1, False), (2, 0, False), (2, 2, False)]
)
def test_multiview_attachment(count, base, eligible):
    def gl(name, *args):
        assert name == "glGetFramebufferAttachmentParameteriv"

        def query(framebuffer, attachment, key, value):
            assert (framebuffer, attachment) == (0x8D40, 0x8CE0)
            ctypes.cast(value, ctypes.POINTER(ctypes.c_int))[0] = {
                0x9630: count,
                0x9632: base,
            }[key]

        return query

    assert webgl_views._attachment(gl) == eligible
