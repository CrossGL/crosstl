"""Geometry transform feedback must observe every primitive and every emitted position."""

from dataclasses import replace

import pytest

from tests.coverage.test_gles_feedback import _feedback_row
from tests.coverage.test_gles_feedback import _row as _vertex
from tests.coverage.test_gles_images import _run
from tools.coverage import (
    execution,
    gles_compute,
    gles_feedback,
    gles_geometry,
    probes,
    runner,
)
from tools.coverage.model import VOID, Feature, Signature


def _row(name, direction="input"):
    function = name in ("EndPrimitive", "EmitVertex")
    feature = Feature(
        "gles",
        gles_geometry.PROBES[name],
        name,
        Signature(VOID, ()) if function else None,
        crossgl=name if function else "",
        stage="geometry",
    )
    return _feedback_row(feature, direction)


@pytest.mark.parametrize("name", sorted(gles_geometry.PROBES))
def test_geometry_requires_a_single_known_array_and_stage(name):
    row = _row(name)
    assert execution.executable(row)
    assert not execution.executable(replace(row, into="glsl"))
    for changes in (
        dict(name="EndPrimitive" if name == "EmitVertex" else "EmitVertex"),
        dict(language="glsl"),
        dict(category="graphics" if row.feature.category == "function" else "function"),
        dict(stage="vertex"),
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
        ("location = 0", "location = 1"),
        ("position[]", "position[7]"),
        ("in vec4 position", "in vec3 position"),
        ("void main", "uniform float other;\nvoid main"),
        ("void main", "out vec4 other;\nvoid main"),
        ("#version 320 es", "#version 300 es"),
    ):
        bad = native.replace(before, after)
        assert bad != native and not execution.executable(
            replace(row, sources=(bad, target))
        )
        assert "unrun" in gles_feedback.compare((native, bad), name, object())


def test_every_native_and_translated_geometry_stage_matches_its_ordered_outputs():
    rows = []
    for name in sorted(gles_geometry.PROBES):
        for direction in ("input", "output"):
            row = _row(name, direction)
            native, target = row.sources

            # Change only the final output, leaving preceding strip positions intact.
            def damage(text):
                prefix, emit, rest = text.rpartition("EmitVertex();")
                assert emit
                return prefix + "gl_Position = gl_Position.yxzw;" + emit + rest

            rows.extend(
                [
                    row,
                    replace(row, sources=(native, damage(target))),
                    replace(row, sources=(damage(native), target)),
                ]
            )
    results = _run(rows)
    assert len(results) == len(rows)
    for ok, wrong, failed in zip(results[::3], results[1::3], results[2::3]):
        assert ok.outcome == "supported" and ok.runtime == gles_compute.RUNTIME, ok
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail, wrong
        assert (
            not failed.runtime and gles_geometry.NATIVE_MISMATCH in failed.unrun
        ), failed


def test_adjacency_strip_and_invocation_mutations_cannot_pass():
    rows = []
    for name, before, after in (
        ("geometry-input-lines-adjacency", "position[3]", "position[0]"),
        ("geometry-input-triangles-adjacency", "position[5]", "position[4]"),
        ("geometry-invocations", "gl_InvocationID", "0"),
        ("geometry-output-triangle-strip", "EmitVertex();", ""),
    ):
        row = _row(name)
        native, target = row.sources
        prefix, found, rest = target.rpartition(before)
        assert found
        rows.append(replace(row, sources=(native, prefix + after + rest)))
    for result in _run(rows):
        assert (
            result.runtime == gles_compute.RUNTIME and result.outcome == "wrong"
        ), result


def test_incompatible_linked_layout_stays_unmeasured_and_preserves_the_context():
    rows = []
    for name, before, after in (
        ("geometry", "points) in;", "lines) in;"),
        ("geometry", "points, max_vertices", "line_strip, max_vertices"),
        ("geometry", "max_vertices = 1", "max_vertices = 2"),
        ("geometry-invocations", "invocations = 2", "invocations = 3"),
    ):
        row = _row(name)
        native, target = row.sources
        # The unsized array in the original source accommodates a changed input primitive.
        assert before in native
        rows.append(replace(row, sources=(native.replace(before, after), target)))
    *rejected, vertex, geometry = _run(
        [*rows, _vertex("instance-index"), _row("geometry")]
    )
    assert len(rejected) == len(rows)
    for result in rejected:
        assert (
            result.linked
            and not result.runtime
            and "geometry layout differs" in result.unrun
        ), result
    assert vertex.runtime == geometry.runtime == gles_compute.RUNTIME


@pytest.mark.parametrize("name", ["EmitVertex", "EndPrimitive"])
def test_only_native_void_emissions_can_replace_the_direct_buffer_probe(name):
    row = _row(name)
    native, target = row.sources
    for language in ("gles", "crossgl"):
        original = probes.build(row.feature, language)
        direct = runner._row_probe(row.feature, language)
        assert "outp[i] = 0u;" in original.source and "outp" not in direct.source
        assert original.suffix == direct.suffix and original.entry == direct.entry
    for change in (dict(signature=None), dict(crossgl="other"), dict(spelling="other")):
        feature = replace(row.feature, **change)
        assert not execution.executable(replace(row, feature=feature))
        assert not gles_geometry.emission(feature)

    for after in (
        "EmitVertex(); EmitVertex();",
        "EmitVertex(); gl_Position = position[0]; EmitVertex();",
        "EmitVertex(); gl_Position = gl_Position;",
    ):
        bad = native.replace("EmitVertex();", after, 1)
        assert bad != native and not execution.executable(
            replace(row, sources=(bad, target))
        )
        assert "unrun" in gles_feedback.compare((native, bad), name, object())


def test_emitted_point_and_line_break_both_change_transform_feedback():
    rows = []
    for name in ("EmitVertex", "EndPrimitive"):
        for direction in ("input", "output"):
            row = _row(name, direction)
            native, target = row.sources
            call = f"{name}();"
            assert call in target and call in native
            rows.extend(
                (
                    replace(row, sources=(native, target.replace(call, "", 1))),
                    replace(row, sources=(native.replace(call, "", 1), target)),
                )
            )
    results = _run(rows)
    assert len(results) == len(rows)
    for wrong, failed in zip(results[::2], results[1::2]):
        assert wrong.runtime == gles_compute.RUNTIME and wrong.outcome == "wrong", wrong
        assert (
            not failed.runtime and gles_geometry.NATIVE_MISMATCH in failed.unrun
        ), failed
