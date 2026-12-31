"""The raw control shaders must preserve each corner and patch output."""

import os
import re
import struct
from contextlib import ExitStack
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import execution
from tools.coverage import gles_control_pairs as control
from tools.coverage import gles_feedback, gles_tessellation
from tools.coverage import gles_vulkan_pairs as host
from tools.coverage import lowering, probes, runner, validators, vulkan_draws
from tools.coverage.model import PAIR, Result
from tools.tracker.sources import probes as tracker

from .construct_grammar import construct_feature

_ES, _VK = host.DEVICES
_NAMES = ("tessellation-control", "tessellation-patch-output")


def _pair(name, source, target):
    return Result(
        construct_feature(source, name),
        PAIR,
        "supported",
        into=target,
        partner_target=construct_feature(target, name).target,
        sources=("source", "translation"),
    )


@pytest.mark.parametrize("name", _NAMES + (control.VERTICES,))
def test_require_two_matching_control_interfaces(name):
    for other in ("glsl", "spirv"):
        for source, target in (("gles", other), (other, "gles")):
            row = _pair(name, source, target)
            partner = construct_feature(target, name)
            assert execution.executable(row) and not vulkan_draws.accepts(row)
            assert host.accepts(row, partner)
            for delta in (
                dict(category="function"),
                dict(stage="vertex"),
                dict(
                    group=(
                        "BuiltIn.PatchVertices"
                        if name != control.VERTICES
                        else "Decoration.Patch"
                    )
                ),
                dict(target="another-profile"),
                dict(extension="extension"),
            ):
                assert not host.accepts(
                    replace(row, feature=replace(row.feature, **delta))
                )
                assert not host.accepts(row, replace(partner, **delta))
            assert not host.accepts(replace(row, reference="glsl"))
            assert not host.accepts(replace(row, partner_target="profile"))
            assert not host.accepts(replace(row, companion_sources=("a", "b")))
    category = control.PROBES[name]
    for other in ("wgsl", "metal", "gles", "webgl", "hlsl", "slang", "rust"):
        assert not host.runtime("gles", other, name, category)
        if other in ("hlsl", "slang") and name in _NAMES:
            row = _pair(name, other, "gles")
            assert execution.executable(row) and not vulkan_draws.accepts(row)
            assert host.accepts(row, construct_feature("gles", name))
            assert not host.accepts(replace(row, reference="glsl"))
            profile = "hlsl" if other == "slang" and name == control.EXTRA else ""
            assert row.feature.target == profile
            wrong = replace(row.feature, target="" if profile else "hlsl")
            assert not host.accepts(replace(row, feature=wrong))
            runtime = f"{_VK}-to-{_ES}"
            assert host.runtime(other, "gles", name, category) == runtime
            tools = execution.comparison_tools([replace(row, runtime=runtime)])
            assert ("slangc" in tools) == (other == "slang")
            assert ("dxc" in tools) == (other == "hlsl" or bool(profile))
        else:
            assert not host.runtime(other, "gles", name, category)
    assert not host.runtime("gles", "glsl", "tessellation-patch-vertices", "stage")


def test_only_single_owner_initialized_control_outputs():
    feature = construct_feature("gles", _NAMES[1])
    source = probes.build(feature, "gles").source
    assert control.shape(source, feature.name)
    for old, new in (
        ("vertices = 3", "vertices = 4"),
        ("location = 1", "location = 2"),
        ("position[]", "position[3]"),
        ("patch out", "out"),
        ("gl_InvocationID == 0", "gl_InvocationID != 0"),
        ("gl_InvocationID == 0", "true"),
        ("outPosition[gl_InvocationID]", "outPosition[0]"),
        ("position[0]", "position[3]"),
        ("position[0]", "position[-1]"),
        ("position[0]", "position[gl_PrimitiveID]"),
        ("position[0]", "outPosition[0]"),
        ("position[0]", "unknown(position[0])"),
        ("gl_TessLevelInner[0] = 1.0;", ""),
        ("gl_TessLevelOuter[2]", "gl_TessLevelOuter[0]"),
        ("gl_TessLevelOuter[2]", "gl_TessLevelOuter[3]"),
        ("extra = position[0];", "extra = position[0];\nextra = position[1];"),
        ("extra =", "barrier();\nextra ="),
        ("extra =", "// skip\\\nextra ="),
        ("void main", "float f = 0.0;\nvoid main"),
        ("1.0;", "2.0;"),
        ("1.0;", "0.0;"),
    ):
        assert old in source
        assert not control.shape(source.replace(old, new), feature.name), new
    assert not control.shape(source, _NAMES[0])


def test_reject_partial_input_patches_and_unverified_coordinates(monkeypatch):
    class Driver:
        _gl = None

    for width in (0, -1, 4):
        with pytest.raises(ValueError, match="complete input patches"):
            gles_feedback._read(
                Driver(),
                "probe",
                control.STAGE,
                4,
                positions=[()] * 3,
                patch=("tes", width),
            )

    def bad_coordinates(driver, shader, name, count, *, positions, patch):
        assert name == observer
        assert len(positions) == 12 and patch[1] == 3
        # A failed calibration must stop before reading any control shader.
        return bytes(4 * count)

    monkeypatch.setattr(gles_feedback, "_read", bad_coordinates)
    for clockwise, observer in (
        (False, "tessellation-evaluation"),
        (True, "tessellation-winding-cw"),
    ):
        with pytest.raises(RuntimeError, match="unverified ES patch"):
            control.read(Driver(), "probe", control.STAGE, clockwise=clockwise)


@pytest.mark.parametrize(
    "name,width",
    [(n, 3) for n in _NAMES] + [(control.VERTICES, 3), (control.VERTICES, 32)],
)
@pytest.mark.parametrize("source,target", [("gles", "glsl"), ("glsl", "gles")])
def test_every_bounded_output_and_guard_word(name, width, source, target):
    _check_words(name, width, source, target, clockwise=False)


@pytest.mark.parametrize("source", ["hlsl", "slang"])
@pytest.mark.parametrize("name", _NAMES)
def test_every_clockwise_control_and_patch_word(name, source):
    _check_words(name, 3, source, "gles", clockwise=True)


def _check_words(name, width, source, target, *, clockwise):
    row = _pair(name, source, target)
    es, vk = [], []
    extra = name == _NAMES[1]
    scale = width if name == control.VERTICES else 2
    for start in range(1, 4 * width + 1, width):
        a, b, c = ((i, i * i, 13 - 2 * i, 1 + i**3) for i in range(start, start + 3))
        # The two devices start on the same corner and traverse in opposite
        # orders. Neither the translated text nor the other driver is an oracle.
        for point in ((b, a, c) if clockwise else (b, c, a)):
            es.extend(scale * v for v in point)
            es.extend((1,) * 4)
            if extra:
                es.extend(a)
        for point in ((b, c, a) if clockwise else (b, a, c)):
            vk.extend(scale * v for v in point)
        vk.extend((-11, -12, -13, -14))
    es.extend([-99] * (40 if extra else 28))
    records = [
        dict(
            device=device,
            context="Mesa",
            pixels=struct.pack(f"<{len(data)}f", *data).hex(),
        )
        for device, data in ((_ES, es), (_VK, vk))
    ]
    runtime = f"{_ES}-to-{_VK}" if source == "gles" else f"{_VK}-to-{_ES}"
    good = host._compare(row, *records, input_points=width)
    assert good.runtime == runtime and good.outcome == "supported"
    for side, record in enumerate(records):
        changed = records.copy()
        changed[side] = record | dict(pixels=record["pixels"][:-8])
        assert not host._compare(row, *changed, input_points=width).runtime
        for word in range(len(record["pixels"]) // 8):
            data = bytearray.fromhex(record["pixels"])
            data[4 * word] ^= 1
            changed[side] = record | dict(pixels=data.hex())
            result = host._compare(row, *changed, input_points=width)
            if side == int(source != "gles"):
                assert not result.runtime and "native probe diverged" in result.unrun
                assert f"word {word}," in result.unrun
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
                name=name,
                outcome="supported",
                unrun=[blocked.unrun],
            )
        ],
    )
    (finding,) = tracker.matrix(
        dict(pairs=[cell], matrix=dict(commit="abc")), "o/r"
    ).findings
    assert finding.key == f"pair-check/{source}/runtime/{runtime}"


def test_driver_must_accept_the_requested_patch_width():
    class Driver:
        def glGetProgramiv(self, program, key, out):
            out._obj.value = (3, 0x4, 0x0202, 0x0901, 0)[key - 0x8E75]

        def _gl(self, name, *_):
            if name == "glGetIntegerv":

                def read(key, out):
                    assert key == 0x8E72
                    out._obj.value = 3

                return read
            assert name == "glPatchParameteri"
            return lambda key, count: writes.append((key, count))

    writes = []
    with pytest.raises(RuntimeError, match="input patch width"), ExitStack() as stack:
        gles_tessellation.modes(
            Driver(), stack, None, "tessellation-evaluation", input_width=32
        )
    assert writes == [(0x8E72, 32), (0x8E72, 3)]


def test_missing_or_bad_native_width_prevents_execution_credit(monkeypatch, tmp_path):
    row = _pair(control.VERTICES, "gles", "glsl")

    def draw(items, root, input_points):
        assert items == [(2, row)]
        if missing == input_points:
            yield 2, replace(row, unrun="no matching native readback")
        else:
            yield 2, replace(row, runtime=host.TO_VULKAN)

    monkeypatch.setattr(host, "_draw", draw)
    for missing in (3, 32):
        ((index, result),) = host.run([(2, row)], tmp_path)
        assert index == 2 and not result.runtime
        assert "no matching native readback" in result.unrun
        assert f"Input patch width {missing}" in result.unrun


def _control_rows(names, routes=(("gles", "glsl"), ("glsl", "gles"))):
    from tests.coverage.test_linking import _context

    device = runtimes.provision(runtimes.RUNTIMES[_VK])
    if not device.available or not _context("opengles"):
        pytest.skip("the two Mesa drivers are required")
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    jobs = [
        (construct_feature(a, name), PAIR, b, construct_feature(b, name))
        for name in names
        for a, b in routes
    ]
    return runner.run(jobs, workers=1)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires ES and Vulkan"
)
def test_control_detects_a_bad_corner_level_and_patch_value():
    cases = []
    for row in _control_rows(_NAMES):
        assert row.outcome == "supported" and execution.executable(row)
        cases.append((row, None, ""))
        extra = row.feature.name == _NAMES[1]
        for side, source in enumerate(row.sources):
            es = side == int(row.feature.language != "gles")
            (value,) = re.findall(r"outPosition\[gl_InvocationID\] = ([^;]+);", source)
            # A bad level or mismatch between extra and position[0] poisons
            # all active Vulkan pixels, including each corner of each patch.
            # The final doubled Z is already the patch mismatch marker -22.
            changes = [
                (
                    value,
                    f"({value}) * vec4(1,1,1,2)",
                    (12, 3) if es or not extra else (47, 0),
                ),
                ("Outer[1] = 1.0;", "Outer[1] = 0.5;", (12, 5) if es else (48, 0)),
            ]
            if extra:
                changes.append(
                    (
                        "extra = position[0]",
                        "extra = position[1]",
                        (48, 8) if es else (47, 0),
                    )
                )
            for old, new, (count, first) in changes:
                assert source.count(old) == 1
                programs = list(row.sources)
                programs[side] = source.replace(old, new)
                reason = f"{count} output words differ. The first, word {first},"
                cases.append((replace(row, sources=tuple(programs)), side, reason))
    results, devices = execution.run(
        [case for case, _, _ in cases], f"{_ES},{_VK}", workers=1
    )
    assert len(results) == 24 and set(devices) == {_ES, _VK}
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


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires ES and Vulkan"
)
def test_fixed_input_count_breaks_exactly_one_of_two_launches():
    cases = []
    for row in _control_rows((control.VERTICES,)):
        assert row.outcome == "supported" and execution.executable(row)
        cases.append((row, None, ""))
        for side, source in enumerate(row.sources):
            count = "float(gl_PatchVerticesIn)"
            assert source.count(count) == 1
            for fixed, wrong in ((3, 32), (32, 3)):
                # Keep W dynamic. A compiler can drop an entirely unused
                # built-in, in which case interface validation blocks the draw.
                gain = f"vec4({fixed}.0, {fixed}.0, {fixed}.0, {count})"
                programs = list(row.sources)
                programs[side] = source.replace(count, gain)
                cases.append(
                    (
                        replace(row, sources=tuple(programs)),
                        side,
                        f"Input patch width {wrong}",
                    )
                )
    results, devices = execution.run(
        [case for case, _, _ in cases], f"{_ES},{_VK}", workers=1
    )
    assert len(results) == 10 and set(devices) == {_ES, _VK}
    for result, (_, side, reason) in zip(results, cases, strict=True):
        runtime = f"{_ES}-to-{_VK}" if result.into == "glsl" else f"{_VK}-to-{_ES}"
        if side is None:
            assert result.runtime == runtime and result.outcome == "supported"
            assert "input widths 3 and 32" in result.detail
            continue
        if side == 0:
            assert not result.runtime and "native probe diverged" in result.unrun
            text = result.unrun
        else:
            assert result.runtime == runtime and result.outcome == "wrong"
            text = result.detail
        assert reason in text and "36 output words differ. The first, word 0," in text


@pytest.mark.parametrize("language", ("hlsl", "slang"))
def test_only_initialized_hull_helpers_can_run(language):
    feature = construct_feature(language, control.EXTRA)
    probe = probes.build(feature, language)
    source = runner.translate(
        probe.source,
        probe.suffix,
        runner.OUTPUT_BACKENDS["gles"],
        runner.INPUT_BACKENDS[language],
        **runner.probe_options(feature),
    )
    assert control.shape(source, feature.name, hull=True)
    assert not control.shape(source, feature.name)
    assert not control.shape(source, control.VERTICES, hull=True)
    for old, new in (
        ("barrier();", ""),
        ("barrier();", "if (gl_InvocationID == 0) barrier();"),
        ("uint(gl_InvocationID)", "uint(3)"),
        ("tc_in_position[id]", "tc_in_position[id + 1u]"),
        ("tc_in_position[id]", "tc_out_position[id]"),
        ("tc_in_position[id]", "unknown(tc_in_position[id])"),
        ("tc_in_position[0]", "tc_in_position[id]"),
        ("tc_in_position[0]", "tc_in_position[3]"),
        ("output_.inside = 1.0;", ""),
        ("output_.edges[1] = 1.0;", "output_.edges[0] = 1.0;"),
        ("output_.extra =", "barrier(); output_.extra ="),
        ("output_.extra =", "// skip\\\noutput_.extra ="),
        ("gl_InvocationID == 0", "gl_InvocationID != 0"),
        ("hs_patch.edges[2]", "hs_patch.edges[3]"),
        ("1.0;", "0.0;"),
    ):
        assert source.count(old)
        assert not control.shape(source.replace(old, new), feature.name, hull=True), new


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires ES and Vulkan"
)
def test_compare_clockwise_hulls_with_the_original_compilers(monkeypatch):
    if not all(lowering.can_lower(language) for language in ("hlsl", "slang")):
        pytest.skip("requires the HLSL and Slang compilers")
    rows = _control_rows(_NAMES, (("hlsl", "gles"), ("slang", "gles")))
    assert len(rows) == 4
    cases = []
    for row in rows:
        assert row.outcome == "supported" and execution.executable(row)
        source, es = row.sources
        original = probes.build(row.feature, row.feature.language)
        assert source == original.source
        cases.append((row, "clean", ""))
        extra = row.feature.name == control.EXTRA
        if extra:
            damaged = es.replace("tc_in_position[0]", "tc_in_position[1]")
            word = "48 output words differ. The first, word 8,"
        else:
            damaged = es.replace(" * 2.0", " * vec4(2, -2, 2, 2)")
            word = "12 output words differ. The first, word 1,"
        incorrect = source.replace("edges[1] = 1.0;", "edges[1] = 0.5;")
        assert es != damaged and source != incorrect
        cases.append((replace(row, sources=(source, damaged)), "target", word))
        cases.append(
            (
                replace(row, sources=(incorrect, es)),
                "native",
                "48 output words differ. The first, word 0,",
            )
        )
    selection = f"{_VK}-to-{_ES}"
    observed, devices = execution.run(
        [row for row, _, _ in cases], selection, workers=1
    )
    assert set(devices) == {_ES, _VK}
    for result, (_, kind, words) in zip(observed, cases, strict=True):
        if kind == "native":
            assert not result.runtime and "native probe diverged" in result.unrun
            assert words in result.unrun
        elif kind == "target":
            assert result.runtime == selection and result.outcome == "wrong"
            assert words in result.detail
        else:
            assert result.runtime == selection and result.outcome == "supported"
    # Having already compiled both original shaders does not authorize
    # substituting the direct Slang SPIR-V route for a missing DXC proof.
    (patch,) = (row for row in rows if row.feature.target == "hlsl")

    def unavailable(source, *, stage):
        assert stage == control.STAGE and source == patch.sources[0]
        return "", "missing checked HLSL output"

    monkeypatch.setattr(validators, "checked_slang_hlsl", unavailable)
    (missing,), _ = execution.run([patch], selection, workers=1)
    assert not missing.runtime and "missing checked HLSL output" in missing.unrun
