"""Mixed vertex comparisons require the complete native feedback and Vulkan capture."""

import os
import struct
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import (
    execution,
    gles_qualifiers,
    gles_vertex_pairs,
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
    "vertex",
    "point-size",
    "clip-distance",
    "cull-distance",
    "invariant-position",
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


@pytest.mark.parametrize("name", _NAMES)
def test_require_both_vertex_profiles(name):
    languages = {"glsl", "rust", "spirv", "slang", "wgsl", "hlsl"}
    if name == "invariant-position":
        languages -= {"hlsl", "slang"}
    if name == "point-size":
        languages -= {"wgsl", "hlsl"}
    if name == "cull-distance":
        languages.remove("wgsl")
    for other in languages:
        for source, target in (("gles", other), (other, "gles")):
            row = _pair(name, source, target)
            partner = construct_feature(target, name)
            assert execution.executable(row) and not vulkan_draws.accepts(row)
            assert gles_vulkan_pairs.accepts(row, partner)
            for delta in (
                dict(category="function"),
                dict(stage="fragment"),
                dict(target="other-profile"),
                dict(group="BuiltIn.Layer"),
                dict(extension="other"),
            ):
                changed = replace(row, feature=replace(row.feature, **delta))
                assert not gles_vulkan_pairs.accepts(changed)
                assert not gles_vulkan_pairs.accepts(row, replace(partner, **delta))
            for delta in (
                dict(direction="input"),
                dict(into=source),
                dict(reference="glsl"),
                dict(partner_target="other-profile"),
            ):
                assert not gles_vulkan_pairs.accepts(replace(row, **delta))
    row = _pair(name, "gles", "glsl")
    for language in {"webgl", "wgsl", "hlsl", "slang", "metal"} - languages:
        assert not gles_vulkan_pairs.accepts(replace(row, into=language))


def test_only_the_invariant_probe_accepts_an_invariant_declaration():
    feature = construct_feature("gles", "invariant-position")
    source = probes.build(feature, "gles").source
    declaration = "invariant gl_Position;"
    assert declaration in source
    assert gles_vertex_pairs.shape(source, feature.name)
    assert not gles_vertex_pairs.shape(source, "vertex")
    for other in ("invariant position;", declaration * 2, "#define invariant"):
        assert not gles_vertex_pairs.shape(
            source.replace(declaration, other), feature.name
        )
    # A missing guarantee must reach the tree check after feedback.
    assert gles_vertex_pairs.shape(source.replace(declaration, ""), feature.name)


def test_feedback_requires_an_active_unconditional_assignment():
    feature = construct_feature("gles", "clip-distance")
    shader = probes.build(feature, "gles").source
    assert gles_vertex_pairs.shape(shader, feature.name)
    for old, new in (
        ("gl_ClipDistance[0]", "gl_CullDistance[0]"),
        ("gl_ClipDistance[0]", "gl_ClipDistance[gl_VertexID]"),
        ("gl_Position =", "if (position.x > 0.) gl_Position ="),
        ("position.x", "position[4]"),
        ("location = 0", "location = 1"),
        ("precision", "uniform float x; precision"),
        ("require", "enable"),
    ):
        assert old in shader
        assert not gles_vertex_pairs.shape(shader.replace(old, new), feature.name)


@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("source,target", [("gles", "glsl"), ("glsl", "gles")])
def test_each_position_extra_and_guard_word_is_observed(
    name, source, target, monkeypatch
):
    row = _pair(name, source, target)
    es = []
    vk = [(-11, -12, -13, -14)] * 16
    for i, position in enumerate(
        (
            (-1.5, 0.5, 1, 2),
            (0.25, -0.75, 1.5, 3),
            (1, 1.75, 0.5, 4),
            (-0.5, -1.25, 2, 1.5),
        )
    ):
        es.extend(position)
        vk[4 + i] = position
        if name not in ("vertex", "invariant-position"):
            extra = 2 if name == "point-size" else position[0] / 2
            es.append(extra)
            vk[8 + i] = (extra, -3, -5, -7)
    es.extend([-99] * 4)
    records = [
        dict(
            device=_ES,
            context="OpenGL ES 3.2 Mesa",
            pixels=struct.pack(f"<{len(es)}f", *es).hex(),
        ),
        dict(
            device=_VK,
            context="llvmpipe Mesa",
            pixels=b"".join(struct.pack("<4f", *p) for p in vk).hex(),
        ),
    ]
    device = f"{_ES}-to-{_VK}" if source == "gles" else f"{_VK}-to-{_ES}"
    if name == "invariant-position":
        es_source = row.sources[int(target == "gles")]

        def missing(text, feature):
            assert (text, feature) == (es_source, name)
            return False

        def unavailable(text, feature):
            raise RuntimeError("no intermediate tree")

        monkeypatch.setattr(gles_qualifiers, "qualified", unavailable)
        blocked = gles_vulkan_pairs._compare(row, *records)
        assert not blocked.runtime and "no intermediate tree" in blocked.unrun
        monkeypatch.setattr(gles_qualifiers, "qualified", missing)
        lost = gles_vulkan_pairs._compare(row, *records)
        if source == "gles":
            assert not lost.runtime and "native vertex tree lacks" in lost.unrun
        else:
            assert lost.runtime == device and lost.outcome == "wrong"
            assert execution.failure(lost.detail) == execution.LOST_INVARIANCE
            absent = gles_vulkan_pairs._compare(row, {}, records[1])
            assert not absent.runtime and "missing" in absent.unrun
        monkeypatch.setattr(gles_qualifiers, "qualified", lambda text, feature: True)
    good = gles_vulkan_pairs._compare(row, *records)
    assert good.runtime == device and good.outcome == "supported"
    for side, record in enumerate(records):

        def changed(**edits):
            args = records.copy()
            args[side] = record | edits
            return gles_vulkan_pairs._compare(row, *args)

        assert not changed(pixels=record["pixels"][:-2]).runtime
        assert not changed(device=records[1 - side]["device"]).runtime
        assert not changed(context="").runtime
        assert not changed(unrun="missing context").runtime
        for word in range(len(record["pixels"]) // 8):
            data = bytearray.fromhex(record["pixels"])
            data[4 * word] ^= 1
            result = changed(pixels=data.hex())
            if side == int(source != "gles"):
                assert not result.runtime and "native probe diverged" in result.unrun
                blocked = result
            else:
                assert result.runtime == device and result.outcome == "wrong"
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
                name=name,
                outcome="supported",
                unrun=[blocked.unrun],
            )
        ],
    )
    (finding,) = tracker.matrix(
        dict(pairs=[cell], matrix=dict(commit="abc")), "o/r"
    ).findings
    assert finding.key == f"pair-check/{source}/runtime/{device}"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires ES and Vulkan"
)
def test_real_feedback_and_capture_discriminate_both_directions():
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
    cases, axes, qualifiers = [], [], []
    for row in runner.run(jobs, workers=1):
        assert row.outcome == "supported" and execution.executable(row)
        before, after = {
            "vertex": ("position * 2.0", "position * 3.0"),
            "invariant-position": ("position * 2.0", "position * 3.0"),
            "point-size": ("gl_PointSize = 2.0", "gl_PointSize = 3.0"),
        }.get(row.feature.name, ("position.x", "position.y"))
        original, output = row.sources
        assert before in original and before in output
        damaged = output.replace(before, after)
        cases.extend(
            (
                row,
                replace(row, sources=(original, damaged)),
                replace(row, sources=(original.replace(before, after), damaged)),
            )
        )
        if row.feature.name == "invariant-position":
            declaration = "invariant gl_Position;"
            for side in (0, 1):
                programs = list(row.sources)
                assert declaration in programs[side]
                programs[side] = programs[side].replace(declaration, "")
                qualifiers.append((replace(row, sources=tuple(programs)), side))
        if row.feature.name == "vertex":
            # A Y flip or a change to W alone must be visible before perspective division.
            for component, factors in ((1, "2,-2,2,2"), (3, "2,2,2,1")):
                for side in (0, 1):
                    programs = list(row.sources)
                    programs[side] = programs[side].replace(
                        before, f"position * vec4({factors})"
                    )
                    origin = int(row.feature.language != "gles")
                    word = (16 if side != origin else 0) + component
                    axes.append((replace(row, sources=tuple(programs)), side, word))

    results, devices = execution.run(
        cases + [case for case, _, _ in axes] + [case for case, _ in qualifiers],
        f"{_ES},{_VK}",
        workers=1,
    )
    assert len(results) == 42 and set(devices) == {_ES, _VK}
    for i in range(0, len(cases), 3):
        good, bad, both = results[i : i + 3]
        expected = f"{_ES}-to-{_VK}" if good.into == "glsl" else f"{_VK}-to-{_ES}"
        count = 16 if good.feature.name in ("vertex", "invariant-position") else 4
        assert good.runtime == expected and good.outcome == "supported"
        assert bad.runtime == expected and bad.outcome == "wrong"
        assert f"{count} output words differ" in bad.detail
        assert not both.runtime and f"{count} output words differ" in both.unrun
    for result, (_, side, word) in zip(
        results[len(cases) : len(cases) + len(axes)], axes, strict=True
    ):
        reason = f"4 output words differ. The first, word {word},"
        if side == 0:
            assert not result.runtime and reason in result.unrun
        else:
            assert result.outcome == "wrong" and reason in result.detail

    for result, (case, side) in zip(results[-4:], qualifiers, strict=True):
        if side == 0:
            assert not result.runtime and "native" in result.unrun
        elif case.into == "gles":
            assert result.runtime and result.outcome == "wrong"
            assert execution.failure(result.detail) == execution.LOST_INVARIANCE
        else:
            # An unexpected Vulkan interface is never submitted to the driver.
            assert not result.runtime and "interface-changed" in result.unrun
