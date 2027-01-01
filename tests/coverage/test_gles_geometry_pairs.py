"""Geometry inputs remain observable on both sides of the ES and Vulkan boundary."""

import os
import re
import struct
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import (
    execution,
    gles_geometry_pairs,
    gles_vulkan_pairs,
    lowering,
    probes,
    runner,
    validators,
    vulkan_draws,
)
from tools.coverage.model import PAIR, Result
from tools.tracker.sources import probes as tracker

from .construct_grammar import construct_feature

_ES, _VK = gles_vulkan_pairs.DEVICES
_NAMES = (
    "geometry",
    "geometry-input-lines",
    "geometry-input-triangles",
    "geometry-input-lines-adjacency",
    "geometry-input-triangles-adjacency",
)


def _pair(name, source, target):
    partner = construct_feature(target, name)
    return Result(
        construct_feature(source, name),
        PAIR,
        "supported",
        into=target,
        partner_target=partner.target,
        sources=("source", "translation"),
    )


@pytest.mark.parametrize("name", (*_NAMES, "geometry-invocations"))
def test_require_matching_primitives_and_profiles(name):
    for other in ("glsl", "spirv", "hlsl", "slang", "rust"):
        for source, target in (("gles", other), (other, "gles")):
            row = _pair(name, source, target)
            partner = construct_feature(target, name)
            assert execution.executable(row) and not vulkan_draws.accepts(row)
            assert gles_vulkan_pairs.accepts(row, partner)
            for delta in (
                dict(category="function"),
                dict(stage="vertex"),
                dict(group="ExecutionMode.OutputPoints"),
                dict(target="other-profile"),
                dict(extension="other"),
            ):
                changed = replace(row, feature=replace(row.feature, **delta))
                assert not gles_vulkan_pairs.accepts(changed)
                assert not gles_vulkan_pairs.accepts(row, replace(partner, **delta))
            assert not gles_vulkan_pairs.accepts(replace(row, reference="glsl"))
            assert not gles_vulkan_pairs.accepts(replace(row, partner_target="other"))
    row = _pair(name, "gles", "glsl")
    for target in ("wgsl", "metal", "gles", "webgl"):
        assert not gles_vulkan_pairs.accepts(replace(row, into=target))


def test_single_emission_uses_defined_positions_from_the_expected_primitive():
    feature = construct_feature("gles", "geometry-input-lines-adjacency")
    source = probes.build(feature, "gles").source
    assert gles_geometry_pairs.shape(source, feature.name)
    for old, new in (
        ("location = 0", "location = 1"),
        ("lines_adjacency", "triangles_adjacency"),
        ("lines_adjacency", "lines_adjacency, invocations = 2"),
        ("points", "line_strip"),
        ("max_vertices = 1", "max_vertices = 2"),
        ("position[]", "position[3]"),
        ("position[1]", "position[4]"),
        ("position[1]", "position[gl_PrimitiveIDIn]"),
        ("position[1]", "gl_in[0].gl_Position"),
        ("position[1]", "gl_Position"),
        ("gl_Position =", "if (position[1].x > 0.) gl_Position ="),
        ("EmitVertex();", "EmitVertex(); EmitVertex();"),
        ("EmitVertex();", ""),
        ("precision", "uniform int index; precision"),
    ):
        assert old in source
        assert not gles_geometry_pairs.shape(source.replace(old, new), feature.name)


def test_one_defined_field_feeds_the_stream_append():
    source = """#version 320 es
precision highp float;
precision highp int;
struct GeometryOut {
    vec4 position;
};
layout(location = 0) in vec4 in_position[1];
layout(points) in;
layout(points, max_vertices = 1) out;
void main() {
    GeometryOut output_;
    output_.position = (in_position[0] * 2.0);
    gl_Position = output_.position;
    EmitVertex();
    EndPrimitive();
}
"""
    assert gles_geometry_pairs.shape(source, "geometry")
    assert gles_geometry_pairs.shape(source.replace("* 2.0", "* 3.0"), "geometry")
    for old, new in (
        ("in_position[0]", "in_position[1]"),
        ("in_position[0]", "output_.position"),
        ("output_.position =", "output_.other ="),
        ("= output_.position;", "= output_.other;"),
    ):
        assert not gles_geometry_pairs.shape(source.replace(old, new), "geometry")


@pytest.mark.parametrize("source,target", [("gles", "glsl"), ("glsl", "gles")])
@pytest.mark.parametrize(
    "name", ("geometry-input-triangles-adjacency", "geometry-invocations")
)
def test_every_emission_guard_and_untouched_pixel_is_observed(source, target, name):
    row = _pair(name, source, target)
    es = [
        (-1.5, 0.5, 0.25, 2),
        (-1, -3, 1, 4),
        (2, 6, 3, 8),
        (12, -4, 8, 16),
        (-99,) * 4,
    ]
    vk = [(-11, -12, -13, -14)] * 16
    for i, slot in enumerate((8, 1, 14, 7)):
        vk[slot] = (0.5, 0.5, (i + 1) / 8, 1 / (2 << i))
    if name == "geometry-invocations":
        # Capture each primitive's first clip position, then its double.
        es = [
            (-0.75, 0.25, 0.125, 1),
            (-1.5, 0.5, 0.25, 2),
            (-0.5, -1.5, 0.5, 2),
            (-1, -3, 1, 4),
            (1, 3, 1.5, 4),
            (2, 6, 3, 8),
            (6, -2, 4, 8),
            (12, -4, 8, 16),
            (-99,) * 4,
        ]
        # Two ordered blends at each pixel, each weighting the previous
        # color by its own reciprocal W. The twelve clear pixels stay put.
        vk[8] = (-4.75, -5.25, -6.3125, -6)
        vk[1] = (-0.75, -0.875, -1.3125, -1.375)
        vk[14] = (0.21875, 0.1875, 0.015625, -0.28125)
        vk[7] = (0.4453125, 0.4375, 0.4296875, -0.0390625)
    records = [
        dict(
            device=device,
            context="Mesa",
            pixels=b"".join(struct.pack("<4f", *p) for p in data).hex(),
        )
        for device, data in ((_ES, es), (_VK, vk))
    ]
    runtime = f"{_ES}-to-{_VK}" if source == "gles" else f"{_VK}-to-{_ES}"
    good = gles_vulkan_pairs._compare(row, *records)
    assert good.runtime == runtime and good.outcome == "supported"
    for side, record in enumerate(records):
        changed = records.copy()
        changed[side] = record | dict(pixels=record["pixels"][:-8])
        assert not gles_vulkan_pairs._compare(row, *changed).runtime
        for word in range(len(record["pixels"]) // 8):
            data = bytearray.fromhex(record["pixels"])
            data[4 * word] ^= 1
            changed[side] = record | dict(pixels=data.hex())
            result = gles_vulkan_pairs._compare(row, *changed)
            if side == int(source != "gles"):
                assert not result.runtime and "native probe diverged" in result.unrun
                blocked = result
            else:
                assert result.runtime == runtime and result.outcome == "wrong"
                assert f"word {word}," in result.detail
    cell = dict(
        source=source,
        target=target,
        executes=True,
        executed=0,
        executions={},
        features=[
            dict(
                category=row.feature.category,
                name=row.feature.name,
                outcome="supported",
                unrun=[blocked.unrun],
            )
        ],
    )
    (finding,) = tracker.matrix(
        dict(pairs=[cell], matrix=dict(commit="abc")), "o/r"
    ).findings
    assert finding.key == f"pair-check/{source}/runtime/{runtime}"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires ES and Vulkan"
)
def test_real_geometry_rejects_adjacent_corners_axis_and_perspective_faults():
    from tests.coverage.test_linking import _context

    device = runtimes.provision(runtimes.RUNTIMES[_VK])
    if not device.available or not _context("opengles"):
        pytest.skip("the two Mesa drivers are required")
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    jobs = [
        (construct_feature(a, name), PAIR, b, construct_feature(b, name))
        for name in _NAMES
        for a, b in (("gles", "glsl"), ("glsl", "gles"))
    ]
    cases = []
    for row in runner.run(jobs, workers=1):
        assert row.outcome == "supported" and execution.executable(row)
        cases.append((row, None, ""))
        for side, source in enumerate(row.sources):
            (expression,) = re.findall(r"gl_Position = ([^;]+);", source)
            # Scaling all coordinates preserves the covered pixels but changes 1/W.
            changes = [f"({expression}) * 2.0"]
            name = row.feature.name
            if name == "geometry":
                changes.extend(
                    (
                        f"({expression}) * vec4(1,-1,1,1)",
                        f"({expression}) * vec4(1,1,1,2)",
                    )
                )
            if name.endswith("adjacency"):
                old, new = ("[1]", "[0]") if "lines" in name else ("[0]", "[1]")
                changes.append(expression.replace(old, new))
            for i, value in enumerate(changes):
                assert value != expression
                programs = list(row.sources)
                programs[side] = source.replace(expression, value)
                es = side == int(row.feature.language != "gles")
                if i == 0:
                    count, first = (16, 0) if es else (4, 7)
                elif name == "geometry":
                    # ES exposes the changed Y or W component. On Vulkan,
                    # the four points move to four previously clear pixels.
                    count, first = (4, 1 if i == 1 else 3) if es else (32, 4)
                else:
                    # Replacing an adjacency input changes all four words
                    # in each point without moving it outside its pixel.
                    count, first = (16, 0) if es else (16, 4)
                reason = f"{count} output words differ. The first, word {first},"
                cases.append((replace(row, sources=tuple(programs)), side, reason))

    _check_geometry_cases(cases, 46)


def _check_geometry_cases(cases, count):
    results, devices = execution.run(
        [case for case, _, _ in cases], f"{_ES},{_VK}", workers=1
    )
    assert len(results) == count and set(devices) == {_ES, _VK}
    for result, (_, side, reason) in zip(results, cases, strict=True):
        runtime = f"{_ES}-to-{_VK}" if result.into == "glsl" else f"{_VK}-to-{_ES}"
        if side is None:
            assert result.runtime == runtime and result.outcome == "supported"
        elif side == 0:
            assert not result.runtime and "native probe diverged" in result.unrun
            assert reason in result.unrun
        else:
            assert result.runtime == runtime and result.outcome == "wrong"
            assert reason in result.detail


def test_only_two_invocations_read_a_defined_point_and_emit_once():
    source = """#version 320 es
precision highp float;
precision highp int;
layout(location = 0) in vec4 position[];
layout(points, invocations = 2) in;
layout(points, max_vertices = 1) out;
void main() {
    gl_Position = position[0] * float(gl_InvocationID + 1);
    EmitVertex();
    EndPrimitive();
}
"""
    name = "geometry-invocations"
    assert gles_geometry_pairs.shape(source, name)
    assert not gles_geometry_pairs.shape(source, "geometry")
    alias = source.replace("gl_InvocationID + 1", "id + 1u")
    assert not gles_geometry_pairs.shape(alias, name)
    local = alias.replace(
        "gl_Position =", "uint id = uint(gl_InvocationID); gl_Position ="
    )
    assert gles_geometry_pairs.shape(local, name)
    assert not gles_geometry_pairs.shape(
        local.replace("uint(gl_InvocationID)", "uint(id)"), name
    )
    # Repetition and reversal are well defined and must reach the readback.
    for replacement in ("0", "1", "(1 - gl_InvocationID)"):
        assert gles_geometry_pairs.shape(
            source.replace("gl_InvocationID", replacement), name
        )
    for old, new in (
        (", invocations = 2", ""),
        ("invocations = 2", "invocations = 1"),
        ("invocations = 2", "invocations = 4"),
        ("points, invocations", "lines, invocations"),
        ("position[]", "position[2]"),
        ("position[0]", "position[1]"),
        ("position[0]", "position[gl_InvocationID]"),
        ("gl_InvocationID", "unknown_id"),
        ("gl_InvocationID", "gl_PrimitiveIDIn"),
        ("gl_Position =", "if (gl_InvocationID == 0) gl_Position ="),
        ("EmitVertex();", ""),
        ("EmitVertex();", "EmitVertex(); EmitVertex();"),
        ("EmitVertex();", "if (gl_InvocationID == 1) EmitVertex();"),
        ("EmitVertex();", "if (gl_InvocationID == 0) EmitVertex();"),
    ):
        assert old in source
        assert not gles_geometry_pairs.shape(source.replace(old, new), name)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires ES and Vulkan"
)
def test_two_invocations_observe_order_each_scale_and_perspective():
    from tests.coverage.test_linking import _context

    device = runtimes.provision(runtimes.RUNTIMES[_VK])
    if not device.available or not _context("opengles"):
        pytest.skip("the two Mesa drivers are required")
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")

    name = "geometry-invocations"
    jobs = [
        (construct_feature(a, name), PAIR, b, construct_feature(b, name))
        for a, b in (("gles", "glsl"), ("glsl", "gles"))
    ]
    cases = []
    for row in runner.run(jobs, workers=1):
        assert row.outcome == "supported" and execution.executable(row)
        cases.append((row, None, ""))
        for side, source in enumerate(row.sources):
            assert source.count("gl_InvocationID") == 1
            es = side == int(row.feature.language != "gles")
            # A swapped pair changes every ES component. Repeating either
            # scale leaves exactly the other invocation's four vectors wrong.
            for substitute, count, first in (
                ("(1 - gl_InvocationID)", 32, 0),
                ("(gl_InvocationID - gl_InvocationID)", 16, 4),
                ("(gl_InvocationID + 1 - gl_InvocationID)", 16, 0),
            ):
                shaders = list(row.sources)
                shaders[side] = source.replace("gl_InvocationID", substitute)
                count, first = (count, first) if es else (16, 4)
                reason = f"{count} output words differ. The first, word {first},"
                cases.append((replace(row, sources=tuple(shaders)), side, reason))
            (expr,) = re.findall(r"gl_Position = ([^;]+);", source)
            for scale, component in (("1,-1,1,1", 1), ("1,1,1,2", 3)):
                shaders = list(row.sources)
                shaders[side] = source.replace(expr, f"({expr}) * vec4({scale})")
                count, first = (8, component) if es else (32, 4)
                reason = f"{count} output words differ. The first, word {first},"
                cases.append((replace(row, sources=tuple(shaders)), side, reason))
    _check_geometry_cases(cases, 22)
