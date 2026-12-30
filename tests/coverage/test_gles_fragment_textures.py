"""Direct fragment texture results, texture units and mip selection in GLSL ES."""

from dataclasses import replace

import pytest

from tests.coverage.test_gles_fragments import _row
from tests.coverage.test_gles_images import _run
from tools.coverage import (
    execution,
    gles_compute,
    gles_fragment_textures,
    gles_fragments,
    probes,
    runner,
)


@pytest.mark.parametrize("name", sorted(gles_fragment_textures.SIGNATURES))
def test_fragment_samples_keep_pair_and_ir_probes_intact(name):
    row = _row(name)
    f = row.feature
    for language in ("gles", "crossgl"):
        baseline = probes.build(f, language)
        direct = runner._row_probe(f, language)
        assert (direct.entry, direct.suffix) == (baseline.entry, baseline.suffix)
        assert "outp[i] = r;" in baseline.source
        assert "outp[" not in direct.source and f"{name}(u0, " in direct.source
        assert ("ivec2(1, -1)" in direct.source) == name.endswith("Offset")
        assert ("uv, 2.0)" in direct.source) == ("Proj" in name)
    for changes in (
        dict(signature=None),
        dict(signature=replace(f.signature, params=f.signature.params[:-1])),
        dict(stage="compute"),
        dict(language="glsl"),
        dict(crossgl=""),
        dict(spelling="other"),
        dict(extension="GL_EXT_other"),
        dict(target="vulkan"),
    ):
        changed = replace(f, **changes)
        assert not gles_fragment_textures.accepts(changed)
        assert not execution.executable(replace(row, feature=changed))
    original = probes.build(f, "gles").source
    assert not execution.executable(replace(row, sources=(original, original)))


def test_fragment_sampler_compares_mip_projection_and_both_offset_axes():
    cases = []
    for direction in ("input", "output"):
        for name, before, after in (
            ("texture", "texture(u0, uv)", "textureLod(u0, uv, 0.0)"),
            ("texture", "texture(u0, uv)", "texture(u0, uv.yx)"),
            ("textureProj", "vec3(uv, 2.0)", "vec3(uv, 1.0)"),
            ("textureOffset", "ivec2(1,", "ivec2(0,"),
            ("textureProjOffset", "-1", "0"),
        ):
            row = _row(name, direction)
            native, target = row.sources
            assert before in native and before in target
            cases.extend(
                [
                    row,
                    replace(row, sources=(native, target.replace(before, after))),
                    replace(row, sources=(native.replace(before, after), target)),
                ]
            )
    results = _run(cases)
    assert len(results) == len(cases)
    for positive, wrong, failed in zip(results[::3], results[1::3], results[2::3]):
        assert (
            positive.runtime == gles_compute.RUNTIME and positive.outcome == "supported"
        ), positive
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail, wrong
        assert (
            not failed.runtime and gles_fragments.NATIVE_MISMATCH in failed.unrun
        ), failed


@pytest.mark.parametrize("direction", ["input", "output"])
def test_fragment_sampling_requires_the_real_linked_sampler_and_unit(direction):
    row = _row("texture", direction)
    native, target = row.sources
    unit = 8 if direction == "input" else 0
    assert "binding = 8" in native and f"binding = {unit}" in target
    altered = target.replace(f"binding = {unit}", "binding = 1")
    inactive = target.replace("texture(u0, uv)", "vec4(uv, 0.0, 1.0)")
    wrong, missing, positive = _run(
        [
            replace(row, sources=(native, altered)),
            replace(row, sources=(native, inactive)),
            row,
        ]
    )
    assert (
        wrong.linked and not wrong.runtime and "fragment interface" in wrong.unrun
    ), wrong
    assert (
        missing.linked and not missing.runtime and "linked sampler" in missing.unrun
    ), missing
    assert (
        positive.runtime == gles_compute.RUNTIME and positive.outcome == "supported"
    ), positive


def test_mip_data_changes_across_draws_and_offsets_wrap_in_both_directions():
    np = pytest.importorskip("numpy")
    data = gles_fragments._expected("textureOffset")
    # At mip two the low-left pixel moves to column one on the top row.
    assert tuple(data[0, 0, 1, 1]) == (2101, 2102, 2103, 2104)
    assert tuple(data[0, 0, 1, 4]) == (2097, 2098, 2099, 2100)
    projection = gles_fragments._expected("textureProjOffset")
    assert tuple(projection[0, 0, 1, 1]) == (1253, 1254, 1255, 1256)
    assert np.all(projection[1, 0, 1:-1, 1:-1] - projection[0, 0, 1:-1, 1:-1] == 8192)
