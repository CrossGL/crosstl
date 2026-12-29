"""Check tessellation-control readbacks with local metadata and genuine ES draws."""

import struct
from dataclasses import replace

import pytest

from tests.coverage.test_gles_feedback import _feedback_row
from tests.coverage.test_gles_images import _run
from tests.coverage.test_gles_tessellation import _row as _evaluation
from tools.coverage import (
    execution,
    gles_compute,
    gles_control,
    gles_feedback,
    probes,
    runner,
)
from tools.coverage.model import Feature


def _row(name="tessellation-control", direction="input"):
    feature = Feature(
        "gles", gles_control.PROBES[name], name, None, stage="tessellation-control"
    )
    return _feedback_row(feature, direction)


@pytest.mark.parametrize("name", sorted(gles_control.PROBES))
def test_use_single_writer_draws_only_for_known_direct_control_rows(name):
    row = _row(name)
    feature = row.feature
    assert execution.executable(row)
    assert not execution.executable(replace(row, into="glsl"))
    native, target = row.sources
    assert "if (gl_InvocationID == 0)" in native
    # The common template may also elect one writer. Make the unsafe variant explicit.
    unguarded = native.replace("if (gl_InvocationID == 0) ", "")
    assert unguarded != native and "gl_TessLevelOuter[0] =" in unguarded
    assert not execution.executable(replace(row, sources=(unguarded, target)))
    for change in (
        dict(stage="tessellation-evaluation"),
        dict(name="tessellation-patch-input"),
        dict(language="glsl"),
        dict(category="function"),
        dict(target="vulkan"),
        dict(extension="unknown"),
        dict(language="crossgl"),
        dict(spelling="other"),
    ):
        invalid = replace(row, feature=replace(feature, **change))
        assert not gles_feedback.accepts(invalid)
        # Desktop rows can have a separate Vulkan reader.
        if invalid.feature.language != "glsl":
            assert not execution.executable(invalid)
    for before, after in (
        ("location = 0", "location = 1"),
        ("vertices = 3", "vertices = 4"),
        ("outPosition[gl_InvocationID] =", "outPosition[0] ="),
        ("gl_InvocationID == 0", "gl_InvocationID < 2"),
        ("if (", "if (gl_InvocationID > 0) { return; } if ("),
        ("if (", "gl_TessLevelOuter[0] = 1.0; if ("),
        ("gl_TessLevelOuter[2]", "gl_TessLevelOuter[1]"),
        ("gl_TessLevelInner[0]", "barrier(); gl_TessLevelInner[0]"),
        ("gl_TessLevelInner[0]", "return;\n        gl_TessLevelInner[0]"),
        ("void main", "uniform float another;\nvoid main"),
    ):
        bad = native.replace(before, after)
        assert bad != native and not execution.executable(
            replace(row, sources=(bad, target))
        )
        assert "unrun" in gles_feedback.compare((native, bad), name, object())
    if name == "tessellation-patch-output":
        bad = native.replace("if (", "extra = position[1]; if (")
        assert "unrun" in gles_feedback.compare((native, bad), name, object())
    for lang in ("gles", "crossgl"):
        other = replace(feature, target="vulkan")
        assert runner._row_probe(other, lang) == probes.build(other, lang)


def test_position_levels_patch_output_and_input_width_are_all_observable():
    rows = []
    for name in sorted(gles_control.PROBES):
        for direction in ("input", "output"):
            row = _row(name, direction)
            native, target = row.sources
            if name == "tessellation-patch-output":
                broken = target.replace("position[0];", "position[1];")
            elif name == "tessellation-patch-vertices":
                broken = target.replace("float(gl_PatchVerticesIn)", "3.0")
            else:
                broken = target.replace("* 2.0", "* 3.0")
            assert broken != target
            rows.extend(
                [
                    row,
                    replace(row, sources=(native, broken)),
                    replace(row, sources=(native, target.replace("0.875", "0.75"))),
                    replace(row, sources=(native.replace("0.5;", "0.25;"), target)),
                ]
            )
    # Repeat evaluation immediately after the four-input patch draws.
    results = _run([*rows, _evaluation()])
    assert len(results) == len(rows) + 1
    for index, result in enumerate(results):
        if index % 4 == 0:
            assert (
                result.outcome == "supported" and result.runtime == gles_compute.RUNTIME
            ), result
        elif index % 4 == 3:
            assert (
                not result.runtime and gles_control.NATIVE_MISMATCH in result.unrun
            ), result
        else:
            assert (
                result.outcome == "wrong" and execution.DIVERGED in result.detail
            ), result


def test_require_complete_control_feedback_and_an_untouched_spare_triangle(monkeypatch):
    row = _row()
    points = iter([0.5, 0, 0, 2, 0, 0.25, 0, 0, 0, 0, 0.125, 0])
    words = tuple(gles_control.expected(row.feature.name, points, -99)) + (-99,) * 4
    assert len(words) == 52 and words[24:] == (-99,) * 28
    data = struct.pack("=52f", *words)
    coordinates = struct.pack(
        "=16f", 1, 0, 0, 2, 0, 1, 0, 2, 0, 0, 1, 2, -99, -99, -99, -99
    )

    def compare(output):
        samples = iter([coordinates, data, output])
        monkeypatch.setattr(gles_feedback, "_read", lambda *_: next(samples))
        return gles_feedback.compare(row.sources, row.feature.name, object())

    assert "incomplete" in compare(data[:-4])["unrun"]
    assert "wrong" in compare(data[:96] + bytes(4) + data[100:])
