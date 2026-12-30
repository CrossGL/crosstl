"""Real OpenGL ES fragment comparisons include the viewport, its guards and both windings."""

from dataclasses import replace

import pytest

from tests.coverage.test_gles_compute import _probe as _compute
from tests.coverage.test_gles_images import _run
from tools.coverage import (
    execution,
    gles_compute,
    gles_fragment_textures,
    gles_fragments,
    probes,
    runner,
)
from tools.coverage.model import Feature, Param, Result, Signature, Type


def _row(name, direction="input"):
    feature = Feature("gles", gles_fragments.PROBES[name], name, None, stage="fragment")
    if name in gles_fragments.DERIVATIVES:
        vector = Type("float", (3,))
        feature = replace(
            feature, crossgl=name, signature=Signature(vector, (Param(vector),))
        )
    if name in gles_fragments.INTERPOLANTS:
        feature = replace(
            feature, crossgl=name, signature=gles_fragments.INTERPOLANTS[name]
        )
    if name in gles_fragment_textures.SIGNATURES:
        feature = replace(
            feature,
            crossgl=name,
            signature=gles_fragment_textures.SIGNATURES[name],
            group="texture-functions",
        )
    native = runner._row_probe(feature, "gles")
    if direction == "input":
        cgl = runner.translate(
            native.source, native.suffix, "cgl", runner.INPUT_BACKENDS["gles"]
        )
    else:
        cgl = runner._row_probe(feature, "crossgl").source
    generated = runner.translate(cgl, ".cgl", "gles", "cgl")
    return Result(feature, direction, "supported", sources=(native.source, generated))


@pytest.mark.parametrize("name", sorted(gles_fragments.PROBES))
def test_only_known_gles_fragment_rows_have_a_host_oracle(name):
    row = _row(name)
    assert execution.executable(row)
    assert not execution.executable(replace(row, into="glsl"))
    for fields in (
        dict(stage="vertex"),
        dict(category="resource"),
        dict(target="vulkan"),
        dict(name="other-fragment"),
    ):
        assert not execution.executable(
            replace(row, feature=replace(row.feature, **fields))
        )
    native = row.sources[0]
    invalid_input = {
        "flat-interpolation": ("flat in", "in"),
        "centroid-interpolation": (
            "location = 0) centroid in",
            "location = 2) centroid in",
        ),
        "sample-interpolation": ("location = 0) sample in", "location = 2) sample in"),
        "noperspective-interpolation": (
            "location = 0) noperspective in",
            "location = 2) noperspective in",
        ),
    }.get(name, ("location = 0) in", "location = 2) in"))
    for before, after in (
        invalid_input,
        ("void main", "uniform int extra;\nvoid main"),
        ("out vec4 color", "out vec3 color"),
        ("void main", "layout(location = 7) in vec4 extra;\nvoid main"),
    ):
        bad = native.replace(before, after)
        assert native != bad and not execution.executable(
            replace(row, sources=(bad, bad))
        )


def test_compute_and_glsl_es_draws_keep_their_results_on_one_link_worker():
    cases = [_compute()]
    # The extension and compiler checks for conservative-depth run in test_gles_qualifiers.
    for name in sorted(gles_fragments.PROBES.keys() - {"conservative-depth"}):
        cases.extend([_row(name, "input"), _compute(), _row(name, "output")])
    cases.append(_compute())
    results = _run(cases)
    assert len(results) == len(cases)
    for case, result in zip(cases, results):
        assert result.feature == case.feature and result.direction == case.direction
        assert (
            result.outcome == "supported"
            and result.runtime == result.linked == gles_compute.RUNTIME
        ), result


def test_fragment_compares_coordinates_discards_flat_values_and_each_attachment():
    cases = []
    for name, before, after in (
        ("fragment", "uv, 0.0, 1.0", "uv, 0.0, 0.0"),
        ("discard", "uv.x < 0.5", "uv.x < 0.25"),
        ("front-facing", "gl_FrontFacing", "true"),
        ("flat-interpolation", "vec4(uv,", "vec4(uv.yx,"),
        ("fragment-coordinate", "gl_FragCoord.z", "0.0"),
        ("fragment-coordinate", "gl_FragCoord.xy", "gl_FragCoord.yx"),
        ("point-coordinate", "gl_PointCoord", "gl_PointCoord.yx"),
        ("point-coordinate", "gl_PointCoord, uv.x", "gl_PointCoord, 0.25"),
        ("primitive-id", "float(gl_PrimitiveID)", "0.0"),
        ("fragment-depth", "uv.x * 0.5", "uv.y * 0.5"),
        (
            "multiple-render-targets",
            "extra = vec4(uv.y, uv.x",
            "extra = vec4(uv.x, uv.y",
        ),
    ):
        row = _row(name)
        native, translated = row.sources
        bad_target = translated.replace(before, after)
        bad_reference = native.replace(before, after)
        assert native != bad_reference and translated != bad_target
        cases.extend(
            [
                replace(row, sources=(native, bad_target)),
                replace(row, sources=(bad_reference, translated)),
            ]
        )
    results = _run(cases)
    assert len(results) == len(cases)
    for wrong, failed in zip(results[::2], results[1::2]):
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail, wrong
        if wrong.feature.name == "multiple-render-targets":
            assert "attachment 1" in wrong.detail
        if wrong.feature.name in {"front-facing", "primitive-id"}:
            assert "Draw 1" in wrong.detail
        assert (
            failed.linked
            and not failed.runtime
            and gles_fragments.NATIVE_MISMATCH in failed.unrun
        ), failed


def test_only_direct_helper_probes_use_the_active_quad_to_read_helper_lanes():
    feature = _row("helper-invocation").feature
    for language, flag in (
        ("gles", "gl_HelperInvocation"),
        ("crossgl", "input.helper"),
    ):
        plain = probes.build(feature, language)
        row = runner._row_probe(feature, language)
        assert replace(row, source=plain.source) == plain
        assert flag in plain.source and "dFdx" not in plain.source
        assert (
            flag in row.source
            and "dFdx(lane)" in row.source
            and "dFdy(lane)" in row.source
        )
        for fields in (
            dict(crossgl="unused"),
            dict(spelling="unknown"),
            dict(stage="vertex"),
        ):
            assert not gles_fragments.pipeline(replace(feature, **fields))


def test_helper_flag_and_each_quad_axis_are_observable():
    cases = []
    for direction in ("input", "output"):
        row = _row("helper-invocation", direction)
        native, translated = row.sources
        for before, after in (
            ("gl_HelperInvocation", "false"),
            ("gl_HelperInvocation", "!gl_HelperInvocation"),
            ("dFdx(lane)", "dFdy(lane)"),
            ("dFdy(lane)", "0.0"),
            ("vec4(uv, lane,", "vec4(uv.yx, lane,"),
        ):
            target = translated.replace(before, after)
            reference = native.replace(before, after)
            assert target != translated and reference != native
            cases.append(replace(row, sources=(native, target)))
            cases.append(replace(row, sources=(reference, translated)))
    results = _run(cases)
    assert len(results) == len(cases)
    for wrong, failed in zip(results[::2], results[1::2]):
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail, wrong
        assert not failed.runtime and gles_fragments.NATIVE_MISMATCH in failed.unrun
    # The second draw transposes the triangle and only its y derivative is nonzero.
    assert "Draw 1" in results[6].detail


def test_early_depth_writes_survive_discard_and_affect_the_second_draw():
    cases = []
    for direction in ("input", "output"):
        row = _row("early-fragment-tests", direction)
        native, translated = row.sources
        mode = "layout(early_fragment_tests) in;"
        for language in ("gles", "crossgl"):
            baseline = probes.build(row.feature, language).source
            assert mode in baseline and "discard" not in baseline
        for before, after in ((mode, ""), ("discard;", ";"), ("uv.x <", "uv.y <")):
            bad_target = translated.replace(before, after)
            bad_native = native.replace(before, after)
            assert bad_target != translated and bad_native != native
            cases.append(replace(row, sources=(native, bad_target)))
            cases.append(replace(row, sources=(bad_native, translated)))
    results = _run(cases)
    assert len(results) == len(cases)
    for index, (wrong, failed) in enumerate(zip(results[::2], results[1::2])):
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail, wrong
        assert ("Draw 1" if index % 3 == 0 else "Draw 0") in wrong.detail
        assert not failed.runtime and gles_fragments.NATIVE_MISMATCH in failed.unrun


def test_depth_is_exact_on_both_windings_and_rejects_a_lost_depth_write():
    cases = []
    for direction in ("input", "output"):
        row = _row("fragment-depth", direction)
        native, translated = row.sources
        (write,) = (
            line for line in translated.splitlines() if "gl_FragDepth =" in line
        )
        for replacement in (
            "",
            "gl_FragDepth = uintBitsToFloat(floatBitsToUint(uv.x * 0.5 + 0.25) + 1u);",
            "gl_FragDepth = gl_FrontFacing ? uv.x * 0.5 + 0.25 : 0.0;",
        ):
            cases.append(
                replace(row, sources=(native, translated.replace(write, replacement)))
            )
    results = _run(cases)
    assert len(results) == len(cases)
    for i, wrong in enumerate(results):
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail, wrong
        assert ("Draw 1" if i % 3 == 2 else "Draw 0") in wrong.detail


def test_depth_comparison_and_point_footprints_have_independent_clear_regions():
    np = pytest.importorskip("numpy")
    clear = np.array(gles_fragments._CLEAR)
    depth = gles_fragments._expected("fragment-depth")
    assert len(depth) == 4
    assert np.all(depth[:2, 0, 1:-1, 1:-1, 3] == 1)
    assert np.all(depth[2:] == clear)
    points = gles_fragments._expected("point-coordinate")
    assert (points[0, 0, 1, 1] == (0.125, 0.875, 0.25, 1)).all()
    assert (points[1, 0, 2, 2] == (0.25, 0.75, 0.75, 1)).all()
    assert np.sum(np.all(points[1, 0] == clear, axis=-1)) == 32


def test_discard_and_border_stay_at_the_sentinel():
    np = pytest.importorskip("numpy")
    for name in gles_fragments.PROBES:
        pixels = gles_fragments._expected(
            name, ((0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875))
        )
        clear = np.array(gles_fragments._CLEAR)
        assert np.all(pixels[:, :, [0, -1], :] == clear)
        assert np.all(pixels[:, :, :, [0, -1]] == clear)
        if name == "discard":
            assert np.all(pixels[:, :, 1:-1, 1:3] == clear)
            assert not np.any(pixels[:, :, 1:-1, 3:5] == clear)


def test_missing_host_wrong_reference_and_border_corruption_are_distinct(monkeypatch):
    pytest.importorskip("numpy")
    name = "multiple-render-targets"
    row = _row(name, "output")
    assert "unrun" in gles_fragments.compare(row.sources, name, None)
    expected = gles_fragments._expected(name)
    damaged = expected.copy()
    damaged[1, 1, -1, -1, 3] = 0.0
    samples = iter([damaged, expected, damaged])
    monkeypatch.setattr(gles_fragments, "_read", lambda *_: next(samples))
    assert gles_fragments.compare(row.sources, name, object()) == {
        "unrun": gles_fragments.NATIVE_MISMATCH
    }
    wrong = gles_fragments.compare(row.sources, name, object())
    assert "Draw 1, attachment 1, pixel (5, 5), channel 3" in wrong["wrong"]


@pytest.mark.parametrize("name", sorted(gles_fragments.DERIVATIVES))
def test_only_direct_vec3_derivatives_use_pixel_gradients(name):
    row = _row(name)
    feature = row.feature
    for language in ("crossgl", "gles"):
        original = probes.build(feature, language)
        direct = runner._row_probe(feature, language)
        assert direct.suffix == original.suffix and direct.entry == original.entry
        assert f"vec3 r = {name}(a0);" in direct.source
        assert "outp[i] = r;" in original.source and "outp[" not in direct.source
        assert "uv.x" in direct.source and "uv.y" in direct.source
    # A desktop derivative may run through Vulkan, never this ES host.
    desktop = replace(feature, language="glsl")
    assert not gles_fragments.derivative(desktop)
    assert not gles_fragments.accepts(replace(row, feature=desktop))
    scalar = Type("float")
    for fields in (
        dict(signature=None),
        dict(signature=Signature(scalar, (Param(scalar),))),
        dict(language="crossgl"),
        dict(crossgl=""),
        dict(spelling="other"),
        dict(extension="GL_EXT_other"),
        dict(category="graphics"),
    ):
        changed = replace(feature, **fields)
        assert not gles_fragments.derivative(changed)
        assert not execution.executable(replace(row, feature=changed))
    baseline = probes.build(feature, "gles").source
    assert not execution.executable(replace(row, sources=(baseline, baseline)))


def test_gradients_require_the_right_axis_and_each_signed_lane():
    rows = []
    for name, other in (("dFdx", "dFdy"), ("dFdy", "dFdx"), ("fwidth", "dFdx")):
        for direction in ("input", "output"):
            row = _row(name, direction)
            native, generated = row.sources
            call = f"{name}(a0)"
            assert call in native and call in generated
            rows.extend(
                [
                    replace(
                        row, sources=(native, generated.replace(call, f"{other}(a0)"))
                    ),
                    replace(
                        row, sources=(native, generated.replace(call, f"{call}.zxy"))
                    ),
                    replace(
                        row, sources=(native.replace(call, "vec3(0.0)"), generated)
                    ),
                ]
            )
    results = _run(rows)
    assert len(results) == len(rows)
    for swapped, shuffled, invalid in zip(results[::3], results[1::3], results[2::3]):
        for wrong in (swapped, shuffled):
            assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail
        assert not invalid.runtime and gles_fragments.NATIVE_MISMATCH in invalid.unrun


def test_offset_interpolation_preserves_the_scalar_function_and_the_pair_probes():
    row = _row("interpolateAtOffset")
    for language in ("gles", "crossgl"):
        original = probes.build(row.feature, language)
        direct = runner._row_probe(row.feature, language)
        assert direct.suffix == original.suffix and direct.entry == original.entry
        assert "outp[i] = r;" in original.source and "outp[" not in direct.source
        assert direct.source.count("interpolateAtOffset(") == 2
    for change in (
        dict(signature=None),
        dict(crossgl="interpolateAtSample"),
        dict(spelling="other"),
    ):
        feature = replace(row.feature, **change)
        assert not gles_fragments.interpolant(feature)
        assert not execution.executable(replace(row, feature=feature))
    native, target = row.sources
    for before, after in (
        ("in float uv;", "in vec2 uv;"),
        ("location = 0) in", "location = 2) in"),
    ):
        bad = native.replace(before, after)
        assert bad != native and not execution.executable(
            replace(row, sources=(bad, target))
        )


def test_lost_nonperspective_qualifier_and_wrong_offsets_change_the_pixels():
    cases = []
    for name, before, after in (
        ("noperspective-interpolation", "noperspective in", "in"),
        ("interpolateAtOffset", "0.25", "0.375"),
        ("interpolateAtOffset", "0.375", "0.125"),
    ):
        for direction in ("input", "output"):
            row = _row(name, direction)
            native, target = row.sources
            assert before in target and before in native
            cases.extend(
                (
                    replace(row, sources=(native, target.replace(before, after, 1))),
                    replace(row, sources=(native.replace(before, after, 1), target)),
                )
            )
    results = _run(cases)
    assert len(results) == len(cases)
    for bad, failed in zip(results[::2], results[1::2]):
        assert bad.runtime == gles_compute.RUNTIME and bad.outcome == "wrong", bad
        assert (
            not failed.runtime and gles_fragments.NATIVE_MISMATCH in failed.unrun
        ), failed
