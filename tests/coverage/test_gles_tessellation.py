"""Exercise GLSL ES tessellation on the link context without relying on a source cache."""

import re
import struct
from dataclasses import replace

import pytest

from tests.coverage.test_gles_feedback import _feedback_row
from tests.coverage.test_gles_feedback import _row as _vertex
from tests.coverage.test_gles_images import _run
from tools.coverage import execution, gles_compute, gles_feedback, gles_tessellation
from tools.coverage.model import Feature


def _row(name="tessellation-evaluation", direction="input"):
    feature = Feature(
        "gles",
        gles_tessellation.PROBES[name],
        name,
        None,
        stage="tessellation-evaluation",
    )
    return _feedback_row(feature, direction)


@pytest.mark.parametrize("name", sorted(gles_tessellation.PROBES))
def test_only_known_evaluation_inputs_are_drawn(name):
    row = _row(name)
    assert execution.executable(row)
    assert not execution.executable(replace(row, into="glsl"))
    for changes in (
        dict(stage="tessellation-control"),
        dict(name="tessellation-control"),
        dict(language="glsl"),
        dict(category="function"),
        dict(target="vulkan"),
        dict(extension="unknown"),
        dict(language="crossgl"),
    ):
        invalid = replace(row, feature=replace(row.feature, **changes))
        assert not gles_feedback.accepts(invalid)
        # Desktop rows can have a separate Vulkan reader.
        if invalid.feature.language != "glsl":
            assert not execution.executable(invalid)
    native, target = row.sources
    for before, after in (
        ("location = 0", "location = 2"),
        ("in vec4 position[]", "in vec4 position[1]"),
        ("void main", "uniform vec4 other;\nvoid main"),
        ("void main", "patch in vec4 another;\nvoid main"),
    ):
        bad = native.replace(before, after)
        assert bad != native and not execution.executable(
            replace(row, sources=(bad, target))
        )
        assert "unrun" in gles_feedback.compare((native, bad), name, object())


def test_check_both_evaluation_directions_and_reject_flipped_position_lanes():
    def corrupt(text):
        damaged = re.sub(
            r"gl_Position = [^;]+;", r"\g<0> gl_Position = gl_Position.yxzw;", text
        )
        assert text != damaged
        return damaged

    rows = []
    for name in sorted(gles_tessellation.PROBES):
        for direction in ("input", "output"):
            row = _row(name, direction)
            native, target = row.sources
            rows.extend(
                [
                    row,
                    replace(row, sources=(native, corrupt(target))),
                    replace(row, sources=(corrupt(native), target)),
                ]
            )
    results = _run(rows)
    assert len(results) == len(rows)
    for ok, wrong, failed in zip(results[::3], results[1::3], results[2::3]):
        assert ok.outcome == "supported" and ok.runtime == gles_compute.RUNTIME, ok
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail, wrong
        assert (
            not failed.runtime and gles_tessellation.NATIVE_MISMATCH in failed.unrun
        ), failed


def test_linked_domain_modes_and_patch_values_are_independently_observable():
    rows = []
    for name, before, after in (
        ("tessellation-winding-cw", ", cw)", ", ccw)"),
        (
            "tessellation-spacing-fractional-odd",
            "fractional_odd_spacing",
            "equal_spacing",
        ),
        ("tessellation-point-mode", ", point_mode", ""),
        ("tessellation-domain-quads", "quads", "triangles"),
        ("tessellation-level-input", "gl_TessLevelOuter[0]", "gl_TessLevelOuter[1]"),
        ("tessellation-patch-input", "extra *", "position[0] *"),
        ("tessellation-domain-isolines", "position[1]", "position[0]"),
    ):
        row = _row(name)
        native, target = row.sources
        assert before in target
        rows.append(replace(row, sources=(native, target.replace(before, after))))
    results = _run([*rows, _vertex("point-size"), _row()])
    assert len(results) == len(rows) + 2
    for result in results[:4]:
        assert (
            result.linked
            and not result.runtime
            and "tessellation layout differs" in result.unrun
        ), result
    for result in results[4:-2]:
        assert (
            result.outcome == "wrong" and result.runtime == gles_compute.RUNTIME
        ), result
    for result in results[-2:]:
        assert (
            result.outcome == "supported" and result.runtime == gles_compute.RUNTIME
        ), result


def test_coordinate_control_must_be_complete_and_have_the_correct_winding(monkeypatch):
    row = _row()

    def position(*values):
        return struct.pack("=4f", *values)

    x, y, z = position(1, 0, 0, 2), position(0, 1, 0, 2), position(0, 0, 1, 2)
    guard = position(*([-99] * 4))
    for data in (None, x + y + z, x + z + y + guard, x + x + z + guard, x + y + z + x):
        reads = iter([data])
        monkeypatch.setattr(gles_feedback, "_read", lambda *_: next(reads))
        verdict = gles_feedback.compare(row.sources, row.feature.name, object())
        assert "coordinate control" in verdict["unrun"]


def test_fractional_even_requires_all_six_triangles_and_their_shared_center():
    name = "tessellation-spacing-fractional-even"
    ring = [
        (1, 0, 0),
        (0.5, 0.5, 0),
        (0, 1, 0),
        (0, 0.5, 0.5),
        (0, 0, 1),
        (0.5, 0, 0.5),
    ]

    def read(center):
        points = [v for i in range(6) for v in (ring[i - 1], ring[i], center)]
        return b"".join(struct.pack("=4f", *v, 2) for v in points) + struct.pack(
            "=4f", *([-99] * 4)
        )

    center = (21845 / 65536, 21845 / 65536, 21846 / 65536)
    data = read(center)

    def expected(raw):
        return tuple(gles_tessellation.expected(name, lambda *_: raw, -99))

    assert len(expected(data)) == 18 * 4
    for damaged in (read((0.25, 0.25, 0.5)), data[:48] + data[:48] + data[96:]):
        with pytest.raises(RuntimeError, match="invalid tessellation coordinate"):
            expected(damaged)
