"""Observe vertex outputs and preserve independent GLES driver validation."""

import struct
from dataclasses import replace

import pytest

from tests.coverage.test_gles_compute import _probe as _compute
from tests.coverage.test_gles_fragments import _row as _fragment
from tests.coverage.test_gles_images import _run
from tools.coverage import (
    execution,
    gles_compute,
    gles_feedback,
    linking,
    probes,
    runner,
)
from tools.coverage.model import Feature, Result


def _row(name, direction="input"):
    feature = Feature("gles", gles_feedback.PROBES[name], name, None, stage="vertex")
    return _feedback_row(feature, direction)


def _feedback_row(feature, direction):
    native = probes.build(feature, "gles")
    if direction == "input":
        cgl = runner.translate(
            native.source, native.suffix, "cgl", runner.INPUT_BACKENDS["gles"]
        )
    else:
        cgl = probes.build(feature, "crossgl").source
    target = runner.translate(cgl, ".cgl", "gles", "cgl")
    return Result(feature, direction, "supported", sources=(native.source, target))


@pytest.mark.parametrize("name", sorted(gles_feedback.PROBES))
def test_feedback_needs_one_known_position_input(name):
    row = _row(name)
    assert execution.executable(row)
    assert not execution.executable(replace(row, into="glsl"))
    for changes in (
        dict(name="invariant-position"),
        dict(language="glsl"),
        dict(category="resource"),
        dict(stage="geometry"),
        dict(target="vulkan"),
        dict(extension="unknown"),
        dict(language="crossgl"),
    ):
        invalid = replace(row, feature=replace(row.feature, **changes))
        assert not gles_feedback.accepts(invalid)
        # Desktop rows can have a separate Vulkan reader.
        if invalid.feature.language != "glsl":
            assert not execution.executable(invalid)
    native = row.sources[0]
    for before, after in (
        ("location = 0", "location = 1"),
        ("void main", "in vec4 other;\nvoid main"),
        ("void main", "uniform float value;\nvoid main"),
        ("in vec4 position", "in vec3 position"),
    ):
        bad = native.replace(before, after)
        assert bad != native and not execution.executable(
            replace(row, sources=(bad, bad))
        )


@pytest.mark.parametrize("extension", [False, True])
def test_original_and_translated_vertices_use_exact_instance_order_and_signed_distances(
    extension,
):
    changes = {
        "vertex": ("position * 2.0", "position * 0.5"),
        "point-size": ("gl_PointSize = 2.0", "gl_PointSize = 3.0"),
        "instance-index": ("gl_InstanceID", "gl_VertexID"),
        "vertex-index": ("gl_VertexID", "gl_InstanceID"),
        "clip-distance": ("position.x", "position.y"),
        "cull-distance": ("position.x", "position.z"),
    }
    rows = []
    for name, (before, after) in changes.items():
        if extension != name.endswith("-distance"):
            continue
        for direction in ("input", "output"):
            row = _row(name, direction)
            native, target = row.sources
            assert before in native and before in target
            rows.extend(
                [
                    row,
                    replace(row, sources=(native, target.replace(before, after))),
                    replace(row, sources=(native.replace(before, after), target)),
                ]
            )
    results = _run(rows)
    assert len(results) == len(rows)
    if extension and all(
        "GL_EXT_clip_cull_distance" in r.unrun and "not supported" in r.unrun
        for r in results
    ):
        pytest.skip("requires GL_EXT_clip_cull_distance on the ES driver")
    for ok, wrong, failed in zip(results[::3], results[1::3], results[2::3]):
        assert ok.outcome == "supported" and ok.runtime == gles_compute.RUNTIME, ok
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail, wrong
        assert (
            not failed.runtime and gles_feedback.NATIVE_MISMATCH in failed.unrun
        ), failed


def test_feedback_interleaves_with_graphics_and_compute_on_one_worker():
    rows = [
        _compute(),
        _row("point-size"),
        _fragment("discard"),
        _row("instance-index"),
        _compute(),
    ]
    results = _run(rows)
    assert len(results) == len(rows)
    for case, result in zip(rows, results):
        assert case.feature == result.feature
        assert (
            result.outcome == "supported" and result.runtime == gles_compute.RUNTIME
        ), result


def test_existing_driver_validation_cannot_substitute_for_a_stopped_readback(
    tmp_path, monkeypatch
):
    row = replace(_row("clip-distance"), linked=gles_compute.RUNTIME)
    monkeypatch.setattr(
        linking, "_link_all", lambda *args, **kwargs: ({}, gles_compute.RUNTIME)
    )
    ((_, result),) = linking.readbacks([(0, row)], tmp_path, 1)
    assert result.linked == gles_compute.RUNTIME and not result.runtime
    assert "driver stopped" in result.unrun


def test_missing_short_and_overwritten_feedback_cannot_pass(monkeypatch):
    row = _row("point-size")

    def compare(driver):
        return gles_feedback.compare(row.sources, row.feature.name, driver)

    assert "unrun" in compare(None)
    words = tuple(gles_feedback._expected(row.feature.name))
    expected = struct.pack(f"={len(words)}f", *words)
    damaged = expected[:-4] + bytes(4)
    samples = iter([expected[:-4], expected, damaged])
    monkeypatch.setattr(gles_feedback, "_read", lambda *_: next(samples))
    assert "incomplete" in compare(object())["unrun"]
    assert f"word {len(words)-1}" in compare(object())["wrong"]


def test_graphics_checks_require_both_original_stages():
    from tools.coverage import gles_fragments

    for row, host in (
        (_row("vertex"), gles_feedback),
        (_fragment("discard"), gles_fragments),
    ):
        for partial in ((), row.sources[:1], row.sources + row.sources):
            assert "unrun" in host.compare(partial, row.feature.name, object())
