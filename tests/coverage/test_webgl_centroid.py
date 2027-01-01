"""An equal color cannot establish an active centroid qualifier or actual MSAA."""

import pytest

from tools.coverage import (
    execution,
    gles_qualifiers,
    webgl,
    webgl_centroid,
    webgl_pairs,
)
from tools.coverage.model import Feature, Result


def _row(target):
    shader = "centroid in vec2 uv;\nvoid main() {}"
    first = "#version 300 es\n" + shader
    second = "#version 330 core\n" + shader if target == "glsl" else first
    return Result(
        Feature("webgl", "graphics", "centroid-interpolation", None, stage="fragment"),
        "pair",
        "supported",
        into=target,
        sources=(first, second),
    )


@pytest.mark.parametrize("target", ("gles", "glsl"))
def test_both_centroid_proofs_are_required(monkeypatch, target):
    row = _row(target)
    values = list(webgl._pixels(row.feature.name))
    first = {"values": values}
    second = {"values": values, "centroid": True}
    device = webgl_pairs.device(target)

    def judge(native=first, translated=second):
        return webgl._judge(
            row, "Chromium and Mesa", [native, translated], device=device
        )

    def output(text, stage):
        assert text in row.sources and stage == "frag"
        if not valid:
            raise RuntimeError("no glslang tree")
        precision = "highp " if text.startswith("#version 300") else ""
        return tree.replace("PRECISION", precision)

    monkeypatch.setattr(gles_qualifiers, "intermediate_tree", output)
    field = "'uv' ( centroid smooth in PRECISION2-component vector of float)"
    body = (
        "0:4  Function Definition: main( ( global void)\n0:5          " + field + "\n"
    )
    interface = "0:?   Linker Objects\n0:?     " + field + "\n"
    tree, valid = "Shader version: 300\n" + body + interface, True
    matched = judge()
    assert matched.outcome == "supported" and matched.runtime == device
    (disabled,), used = execution.run([matched], "none")
    assert not used and not disabled.runtime
    assert not judge(translated=first).runtime
    assert not judge(translated=dict(second, centroid=1)).runtime
    for broken in ({"unrun": "inconclusive control"}, {"values": values[:-1]}):
        assert not judge(native=broken).runtime
        assert not judge(translated=dict(broken, centroid=True)).runtime
    valid = False
    assert not judge().runtime
    valid = True
    for part in (body, interface):
        tree = "Shader version: 300\n" + (body + interface).replace(
            part, part.replace("centroid ", "")
        )
        assert not judge().runtime


def test_centroid_requires_the_exact_four_positions(monkeypatch):
    values = [(0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875)]
    count = 4
    monkeypatch.setattr(webgl_centroid.gles_samples, "_integer", lambda gl, key: count)

    def gl(name, *args):
        assert name == "glGetMultisamplefv"

        def sample(enum, index, xy):
            assert enum == 0x8E50
            xy[:] = values[index]

        return sample

    assert webgl_centroid._positions(gl)
    count = 2
    assert not webgl_centroid._positions(gl)
    count = 4
    values[0] = (0.5, 0.5)
    assert not webgl_centroid._positions(gl)
