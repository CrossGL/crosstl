"""Require the same guarded patches on raw ES and Vulkan."""

import os
import re
import struct
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import (
    execution,
    gles_evaluation_pairs,
    gles_vulkan_pairs,
    lowering,
    probes,
    runner,
    validators,
    vulkan_draws,
    vulkan_tessellation,
)
from tools.coverage.model import PAIR, Result
from tools.tracker.sources import probes as tracker

from .construct_grammar import construct_feature

_ES, _VK = gles_vulkan_pairs.DEVICES
_NAMES = (
    "tessellation-evaluation",
    "tessellation-level-input",
    "tessellation-winding-cw",
    "tessellation-point-mode",
)


_FRACTIONAL = (vulkan_tessellation.EVEN, vulkan_tessellation.ODD)
_PATCH = "tessellation-patch-input"
_DOMAINS = ("tessellation-domain-quads", "tessellation-domain-isolines")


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


@pytest.mark.parametrize("name", _NAMES + _DOMAINS + (_PATCH,) + _FRACTIONAL)
def test_require_matching_evaluation_profiles(name):
    partners = ["glsl", "spirv"]
    if name == _PATCH:
        for source, target in (("gles", "rust"), ("rust", "gles")):
            assert not gles_vulkan_pairs.runtime(source, target, name, "graphics")
    else:
        partners.append("rust")
    if name in _NAMES[:2] + _DOMAINS + (_PATCH,):
        partners.extend(("hlsl", "slang"))
    else:
        for lang in ("hlsl", "slang"):
            for first, second in (("gles", lang), (lang, "gles")):
                assert not gles_vulkan_pairs.runtime(first, second, name, "graphics")
    for other in partners:
        for source, target in (("gles", other), (other, "gles")):
            if name == _PATCH and target in ("hlsl", "slang"):
                assert not gles_vulkan_pairs.runtime(source, target, name, "graphics")
                continue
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


def test_only_initialized_patch_elements_and_positions_are_read():
    feature = construct_feature("gles", "tessellation-level-input")
    source = probes.build(feature, "gles").source
    assert gles_evaluation_pairs.shape(source, feature.name)
    for old, new in (
        ("location = 0", "location = 1"),
        ("triangles", "quads"),
        ("ccw", "cw"),
        ("ccw", "ccw, point_mode"),
        ("equal_spacing", "fractional_even_spacing"),
        ("position[]", "position[32]"),
        ("position[2]", "position[3]"),
        ("position[2]", "position[gl_PrimitiveID]"),
        ("position[2]", "gl_Position"),
        ("gl_TessLevelOuter[0]", "gl_TessLevelOuter[3]"),
        ("gl_TessLevelInner[0]", "gl_TessLevelInner[1]"),
        ("gl_Position =", "if (gl_TessCoord.x > 0.) gl_Position ="),
    ):
        assert old in source
        assert not gles_evaluation_pairs.shape(source.replace(old, new), feature.name)


@pytest.mark.parametrize("name", _FRACTIONAL)
def test_fractional_pairs_require_the_exact_es_layout(name):
    source = probes.build(construct_feature("gles", name), "gles").source
    assert gles_evaluation_pairs.shape(source, name)
    mode = (
        "fractional_even_spacing"
        if name == vulkan_tessellation.EVEN
        else "fractional_odd_spacing"
    )
    for before, after in (
        (mode, "equal_spacing"),
        ("position[2]", "position[3]"),
        ("gl_TessCoord.x", "gl_TessCoord[3]"),
        ("gl_TessCoord.z", "gl_TessLevelOuter[3]"),
        ("ccw", "cw"),
    ):
        assert before in source
        assert not gles_evaluation_pairs.shape(source.replace(before, after), name)


@pytest.mark.parametrize(
    "name,triangles", [(vulkan_tessellation.EVEN, 6), (vulkan_tessellation.ODD, 7)]
)
def test_fractional_pairs_calibrate_both_patches_before_feedback(
    monkeypatch, name, triangles
):
    from tools.coverage import gles_feedback, gles_tessellation

    size = triangles * 3 * 4
    coordinates = gles_evaluation_pairs._values(name, coordinates=True)
    assert coordinates.size == 2 * size + 4
    words = coordinates.view("<f4")
    assert (words[3:size:4] == 2).all()
    assert (words[size + 3 : -4 : 4] == 8).all()
    assert (words[-4:] == -99).all()
    with pytest.raises(ValueError):
        gles_evaluation_pairs.calibrate(None, name, input_points=32)

    def read(driver, shader, feature, count, *, positions, patch):
        assert shader == gles_tessellation.coordinates(name)
        assert feature == name and count == len(coordinates)
        assert len(positions) == 12 and patch[1] == 3
        assert patch[0].startswith("#version 320 es")
        return damaged.tobytes()

    monkeypatch.setattr(gles_feedback, "_read", read)
    for index in (0, size - 1, size, 2 * size - 1, -1):
        damaged = coordinates.copy()
        damaged[index] ^= 1
        with pytest.raises(RuntimeError, match="coordinates"):
            gles_evaluation_pairs.read(None, "probe", name)


def test_independent_coordinate_pass_requires_all_ordered_patches(monkeypatch):
    from tools.coverage import gles_feedback

    name = "tessellation-winding-cw"
    coordinates = b"".join(
        struct.pack("<4f", *xyz, 1 + i**3)
        for i in (1, 4, 7, 10)
        for xyz in ((0, 1, 0), (1, 0, 0), (0, 0, 1))
    ) + struct.pack("<4f", *([-99] * 4))

    def read(driver, shader, feature, count, *, positions, patch):
        assert feature == name and count == 52
        assert patch[1] == 3 and len(positions) == 12
        if shader == "probe":
            calls.append(shader)
            return b"captured"
        return observation

    monkeypatch.setattr(gles_feedback, "_read", read)
    calls = []
    for observation in (
        coordinates[16:48] + coordinates[:16] + coordinates[48:],
        coordinates[:48] * 4 + coordinates[-16:],
        coordinates[:-4],
        coordinates[:-4] + bytes(4),
    ):
        with pytest.raises(RuntimeError, match="unverified ES patch"):
            gles_evaluation_pairs.read(None, "probe", name)
    assert not calls
    observation = coordinates
    assert gles_evaluation_pairs.read(None, "probe", name) == b"captured"
    assert calls == ["probe"]


@pytest.mark.parametrize("source,target", [("gles", "glsl"), ("glsl", "gles")])
def test_every_corner_and_untouched_word_is_observed(source, target):
    _check_words("tessellation-evaluation", source, target)


@pytest.mark.parametrize(
    "source,target",
    [("gles", "glsl"), ("glsl", "gles"), ("hlsl", "gles"), ("slang", "gles")],
)
def test_every_patch_input_and_guard_word(source, target):
    _check_words(_PATCH, source, target)


def _check_words(name, source, target):
    row = _pair(name, source, target)
    es, vk = [], []
    for start in (1, 4, 7, 10):
        a, b, c = ((i, i * i, 13 - 2 * i, 1 + i**3) for i in range(start, start + 3))
        if name == _PATCH:
            i, j = start, start + 1
            a = (i, i * i, 45 - 2 * i, 1 + i**3)
            b = (j + 19, j * j + 37, 84 - 2 * j, 108 + j**3)
            c = (0, 0, 0, 0)
        es.extend((b, c, a))
        vk.extend((b, a, c, (-11, -12, -13, -14)))
    es.append((-99,) * 4)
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
def test_evaluation_detects_wrong_w_y_levels_and_corner_index():
    from tests.coverage.test_linking import _context

    device = runtimes.provision(runtimes.RUNTIMES[_VK])
    if not device.available or not _context("opengles"):
        pytest.skip("the two Mesa drivers are required")
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    jobs = [
        (construct_feature(a, name), PAIR, b, construct_feature(b, name))
        for name in _NAMES + _DOMAINS + (_PATCH,) + _FRACTIONAL
        for a, b in (("gles", "glsl"), ("glsl", "gles"))
    ]
    cases = []
    for row in runner.run(jobs, workers=1):
        assert row.outcome == "supported" and execution.executable(row)
        cases.append((row, None, ""))
        for side, source in enumerate(row.sources):
            (value,) = re.findall(r"gl_Position = ([^;]+);", source)
            es = side == int(row.feature.language != "gles")
            changes = [(f"({value}) * vec4(1,1,1,2)", 12, 3)]
            if row.feature.name in _DOMAINS:
                quad = row.feature.name == _DOMAINS[0]
                # Change only W at (0,0). A quad emits that corner once,
                # and one endpoint of each patch lies on the first line.
                changed = (
                    f"({value}) + vec4(0,0,0,1) * (1.0 - gl_TessCoord.x)"
                    f" * (1.0 - {1 if quad else 2}.0 * gl_TessCoord.y)"
                )
                changes = [(changed, 4, 3 if es else (12 if quad else 0))]
                if quad:
                    exchanged = re.sub(
                        r"gl_TessCoord\.([xy])",
                        lambda m: "gl_TessCoord.y" if m[1] == "x" else "gl_TessCoord.x",
                        value,
                    )
                    changes.append((exchanged, 64 if es else 16, 4 if es else 0))
                else:
                    exchanged = value.replace(
                        "gl_TessCoord.y", "(0.5 - gl_TessCoord.y)"
                    )
                    changes.append((exchanged, 56 if es else 8, 0))
            elif row.feature.name in _FRACTIONAL:
                # Keep patch zero and every boundary vertex exact. Damaging
                # interior W alters six or twelve ES vertices. Each Vulkan
                # triangle then hits the guard instead of its assigned pixel.
                changed = (
                    f"({value}) + (position[0] - vec4(2)) * vec4(0,0,0,1)"
                    " * gl_TessCoord.x * gl_TessCoord.y * gl_TessCoord.z"
                )
                even = row.feature.name == vulkan_tessellation.EVEN
                count, first = (
                    ((6, 83) if even else (12, 87))
                    if es
                    else ((28, 32) if even else (32, 32))
                )
                changes = [(changed, count, first)]
            elif row.feature.name == _PATCH:
                changes = [
                    (value.replace("extra", "position[0]"), 16, 0),
                    (value.replace("position[0]", "position[2]"), 16, 8 if es else 4),
                    (value.replace("extra", "(extra * vec4(1,2,1,1))"), 4, 1),
                ]
            elif row.feature.name == "tessellation-evaluation":
                changes.append((f"({value}) * vec4(1,-1,1,1)", 12, 1))
            elif row.feature.name == "tessellation-level-input":
                changes.append((value.replace("Outer[0]", "Outer[1]"), 48, 0))
            elif row.feature.name == "tessellation-winding-cw":
                # The first control point is second on ES, third on Vulkan.
                changes.append(
                    (value.replace("position[0]", "position[1]"), 16, 4 if es else 8)
                )
            for changed, count, first in changes:
                assert changed != value
                programs = list(row.sources)
                programs[side] = source.replace(value, changed)
                reason = f"{count} output words differ. The first, word {first},"
                cases.append((replace(row, sources=tuple(programs)), side, reason))

    results, devices = execution.run(
        [case for case, _, _ in cases], f"{_ES},{_VK}", workers=1
    )
    assert sum(case.feature.name in _NAMES + _DOMAINS for case in results) == 56
    assert sum(case.feature.name in _FRACTIONAL for case in results) == 12
    assert sum(case.feature.name == _PATCH for case in results) == 14
    assert set(devices) == {_ES, _VK}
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


@pytest.mark.parametrize("language", ("hlsl", "slang"))
def test_only_the_initialized_guarded_domain_helper_is_executed(language, monkeypatch):
    feature = construct_feature(language, "tessellation-level-input")
    probe = probes.build(feature, language)
    raw = runner.translate(
        probe.source,
        probe.suffix,
        runner.OUTPUT_BACKENDS["gles"],
        runner.INPUT_BACKENDS[language],
        **runner.probe_options(feature),
    )
    assert "GL_TESS_CONTROL_SHADER" in raw and "GL_TESS_EVALUATION_SHADER" in raw
    monkeypatch.setattr(validators, "command", lambda _: ())
    assert "missing glslangValidator" in gles_evaluation_pairs.select(raw)[1]
    monkeypatch.setattr(validators, "command", lambda _: ("glslangValidator",))
    monkeypatch.setattr(
        validators,
        "run",
        lambda *_: validators.Verdict(False, "deadline exceeded", timed_out=True),
    )
    active, error = gles_evaluation_pairs.select(raw)
    assert not active and "timed out" in error and "deadline exceeded" in error
    monkeypatch.setattr(validators, "run", lambda *_: validators.Verdict(True))
    active, error = gles_evaluation_pairs.select(raw)
    assert not error and "gl_InvocationID" not in active
    assert not gles_evaluation_pairs.shape(raw, feature.name)
    assert gles_evaluation_pairs.shape(active, feature.name)
    for old, new in (
        ("te_in_position[0]", "te_in_position[3]"),
        ("constants.edges[0]", "constants.edges[3]"),
        ("ds_patch.edges[2] =", "ds_patch.edges[1] ="),
        ("gl_Position = ds_vertex;", "gl_Position = gl_Position;"),
    ):
        assert old in active
        assert not gles_evaluation_pairs.shape(active.replace(old, new), feature.name)


@pytest.mark.parametrize("name,width", zip(_DOMAINS, (4, 2)))
def test_two_dimensional_domain_bounds(name, width):
    feature = construct_feature("gles", name)
    source = probes.build(feature, "gles").source
    assert gles_evaluation_pairs.shape(source, name)
    for old, new in (
        ("position[0]", f"position[{width}]"),
        ("position[0]", "position[gl_PrimitiveID]"),
        ("gl_TessCoord.x", "gl_TessCoord.z"),
        ("gl_TessCoord.x", "gl_TessCoord[2]"),
        ("equal_spacing", "fractional_odd_spacing"),
        ("ccw", "cw"),
        ("ccw", "ccw, point_mode"),
    ):
        assert old in source
        assert not gles_evaluation_pairs.shape(source.replace(old, new), name)


@pytest.mark.parametrize("name,width", zip(_DOMAINS, (4, 2)))
def test_every_guarded_domain_level_is_initialized(name, width, monkeypatch):
    feature = construct_feature("hlsl", name)
    probe = probes.build(feature, "hlsl")
    raw = runner.translate(
        probe.source,
        probe.suffix,
        runner.OUTPUT_BACKENDS["gles"],
        runner.INPUT_BACKENDS["hlsl"],
        **runner.probe_options(feature),
    )
    monkeypatch.setattr(validators, "command", lambda _: ("glslangValidator",))
    monkeypatch.setattr(validators, "run", lambda *_: validators.Verdict(True))
    active, error = gles_evaluation_pairs.select(raw)
    assert not error and active != raw and gles_evaluation_pairs.shape(active, name)
    assignments = [
        (f"ds_patch.edges[{i}]", f"gl_TessLevelOuter[{i}]") for i in range(width)
    ]
    if width == 4:
        assignments.extend(
            (f"ds_patch.inside[{i}]", f"gl_TessLevelInner[{i}]") for i in range(2)
        )
    for target, value in assignments:
        removed = f"{target} = {value};"
        assert removed in active
        assert not gles_evaluation_pairs.shape(active.replace(removed, ""), name)
    for old, new in (
        ("gl_TessCoord.xy", "gl_TessCoord.xz"),
        ("te_in_position[0]", f"te_in_position[{width}]"),
        ("coord.y", "coord.z"),
    ):
        assert old in active
        assert not gles_evaluation_pairs.shape(active.replace(old, new), name)


def test_es_patch_requires_one_shared_vector_and_bounded_reads():
    feature = construct_feature("gles", _PATCH)
    source = probes.build(feature, "gles").source
    assert gles_evaluation_pairs.shape(source, _PATCH)
    for original, changed in (
        ("location = 1", "location = 2"),
        ("patch in", "in"),
        ("vec4 extra;", "vec4 extra[3];"),
        ("extra *", "extra[3] *"),
        ("extra *", "unknown(extra) *"),
        ("position[0]", "position[3]"),
        ("position[0]", "position[gl_PrimitiveID]"),
        ("gl_TessCoord.y", "gl_TessCoord[3]"),
    ):
        assert original in source
        assert not gles_evaluation_pairs.shape(
            source.replace(original, changed), _PATCH
        )


@pytest.mark.parametrize("language", ("hlsl", "slang"))
def test_domain_input_width_and_patch_layout_are_proven_on_both_sides(
    language, monkeypatch, tmp_path
):
    row = _pair(_PATCH, language, "gles")
    assert execution._compiler_languages(row) == (
        ("slang", "hlsl", "gles") if language == "slang" else ("hlsl", "gles")
    )
    probe = probes.build(row.feature, language)
    assert vulkan_tessellation.patch_domain(probe.source)
    for old, new in (
        ("InputPatch<ControlPoint, 3>", "InputPatch<ControlPoint, 32>"),
        ("OutputPatch<ControlPoint, 3>", "OutputPatch<ControlPoint, 1>"),
        ("outputcontrolpoints(3)", "outputcontrolpoints(32)"),
        ("triangle_ccw", "triangle_cw"),
        ('domain("tri")', 'domain("quad")'),
        ('partitioning("integer")', 'partitioning("fractional_odd")'),
        (": POSITION;", ": TEXCOORD0;"),
        (": EXTRA;", ": EXTRA1;"),
    ):
        assert old in probe.source
        module, reason = vulkan_draws._module(
            tmp_path,
            language,
            probe.source.replace(old, new, 1),
            _PATCH,
            0,
            row.feature.target,
        )
        assert not module and reason["outcome"] == "interface-changed"

    raw = runner.translate(
        probe.source,
        probe.suffix,
        runner.OUTPUT_BACKENDS["gles"],
        runner.INPUT_BACKENDS[language],
        **runner.probe_options(row.feature),
    )
    monkeypatch.setattr(validators, "command", lambda _: ("glslangValidator",))
    monkeypatch.setattr(validators, "run", lambda *_: validators.Verdict(True))
    active, error = gles_evaluation_pairs.select(raw)
    assert not error and gles_evaluation_pairs.shape(active, _PATCH)
    for old, new in (
        ("location = 1", "location = 2"),
        ("patch in", "in"),
        ("ds_patch.extra = te_patch_extra;", ""),
        ("te_in_position[0]", "te_in_position[3]"),
        ("constants.extra", "constants.extra[3]"),
    ):
        assert old in active
        assert not gles_evaluation_pairs.shape(active.replace(old, new), _PATCH)


def test_slang_domain_requires_the_checked_hlsl_interface(monkeypatch, tmp_path):
    row = _pair(_PATCH, "slang", "gles")
    source = probes.build(row.feature, "slang").source

    def lower(_, *, stage):
        assert stage == "tessellation-evaluation"
        return intermediate, "missing checked domain"

    monkeypatch.setattr(validators, "checked_slang_hlsl", lower)
    header = source.split("PatchConstants patch_constants", 1)[0]
    domain = header + source[source.rindex('[domain("tri")]') :]
    for intermediate, expected in (
        ("", "unavailable"),
        (
            domain.replace("ControlPoint, 3", "ControlPoint, int(1)"),
            "interface-changed",
        ),
        (domain.replace(": EXTRA;", ": TEXCOORD;"), "interface-changed"),
    ):
        module, reason = vulkan_draws._module(
            tmp_path, "slang", source, _PATCH, 0, row.feature.target
        )
        assert not module and reason["outcome"] == expected
        if not intermediate:
            assert "missing checked domain" in reason["message"]


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires ES and Vulkan"
)
def test_domain_patch_vector_cannot_be_replaced_by_a_corner():
    from tests.coverage.test_linking import _context

    if not runtimes.provision(runtimes.RUNTIMES[_VK]).available or not _context(
        "opengles"
    ):
        pytest.skip("the two Mesa drivers are required")
    if not all(lowering.can_lower(lang) for lang in ("glsl", "hlsl", "slang")):
        pytest.skip("requires GLSL, HLSL and Slang compilers")
    jobs = [
        (
            construct_feature(lang, _PATCH),
            PAIR,
            "gles",
            construct_feature("gles", _PATCH),
        )
        for lang in ("hlsl", "slang")
    ]
    cases = []
    for row in runner.run(jobs, workers=1):
        assert row.outcome == "supported" and execution.executable(row)
        native, translated = row.sources
        assert native == probes.build(row.feature, row.feature.language).source
        wrong_es = translated.replace("constants.extra", "te_in_position[0]")
        wrong_native = native.replace("constants.extra", "patch[0].position")
        assert wrong_es != translated and wrong_native != native
        cases.extend(
            (
                row,
                replace(row, sources=(native, wrong_es)),
                replace(row, sources=(wrong_native, wrong_es)),
            )
        )
    results, used = execution.run(cases, f"{_VK},{_ES}", workers=1)
    assert len(results) == 6 and set(used) == {_VK, _ES}
    for clean, damaged, invalid in (results[:3], results[3:]):
        assert clean.runtime == f"{_VK}-to-{_ES}" and clean.outcome == "supported"
        assert damaged.runtime == clean.runtime and damaged.outcome == "wrong"
        assert not invalid.runtime and "native probe diverged" in invalid.unrun
        for text in (damaged.detail, invalid.unrun):
            assert "16 output words differ. The first, word 0," in text
