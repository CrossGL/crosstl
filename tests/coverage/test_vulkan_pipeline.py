"""Observe the original color and a second draw that depends on fragment execution."""

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes, vulkan_draw
from tests.conformance.interface import InterfaceChanged
from tools.coverage import execution, lowering, runner, validators, vulkan_draws
from tools.coverage.model import PAIR, Result
from tools.coverage.templates import pipeline

from .construct_grammar import construct_feature

_EARLY = "early-fragment-tests"
_HELPER = "helper-invocation"
_RUNTIME = "vulkan-lavapipe"
_FRAGMENT = """OpEntryPoint Fragment %1 "main" %2 %3
OpExecutionMode %1 OriginUpperLeft
OpDecorate %2 Location 0
OpDecorate %3 Location 0
%4 = OpTypeFloat 32
%5 = OpTypeVector %4 2
%6 = OpTypeVector %4 4
%7 = OpTypePointer Input %5
%8 = OpTypePointer Output %6
%2 = OpVariable %7 Input
%3 = OpVariable %8 Output
"""


def test_early_tests_require_the_mode_and_independent_depth_readback():
    mode = "OpExecutionMode %1 EarlyFragmentTests\n"
    assert vulkan_draws.entry(_FRAGMENT + mode, _EARLY) == "main"
    for value in ("", mode * 2, mode.replace("EarlyFragmentTests", "DepthReplacing")):
        with pytest.raises(InterfaceChanged):
            vulkan_draws.entry(_FRAGMENT + value, _EARLY)
    raw = vulkan_draws.expected(_EARLY).view("<f4")
    discard = vulkan_draws.expected("early-discard").view("<f4")
    assert len(raw) == len(discard) == 80
    for pixel in range(16):
        y, x = divmod(pixel, 4)
        color = [(x + 0.5) / 4, (y + 0.5) / 4, 0, 1]
        assert list(raw[pixel * 4 : pixel * 4 + 4]) == color
        assert list(discard[pixel * 4 : pixel * 4 + 4]) == (
            [-11, -12, -13, -14] if x < 2 else color
        )
        assert raw[64 + pixel] == discard[64 + pixel] == 0.375


@pytest.mark.parametrize("language", ["glsl", "spirv", "hlsl", "slang", "rust"])
def test_pipeline_controls_keep_the_native_feature(language):
    f = construct_feature(language, _EARLY)
    assert vulkan_draws.supports(f)
    assert not vulkan_draws.supports(replace(f, target="unproven"))
    assert not vulkan_draws.supports(replace(f, stage="vertex"))
    assert not vulkan_draws.supports(replace(f, category="function"))
    assert not vulkan_draws.supports(replace(f, language="wgsl"))
    assert not vulkan_draws.supports(replace(f, language="gles"))
    control = pipeline.early_discard(f)
    guard = "kill()" if language == "rust" else "discard"
    assert guard in control and "uv.x < 0.5" in control
    assert "input.uv.x < 0.5" in pipeline.early_discard(f, crossgl=True)


@pytest.mark.parametrize("direction", ["input", "output", PAIR])
def test_both_originals_are_retained_and_the_control_is_compiled(
    monkeypatch, direction
):
    f = construct_feature("glsl", _EARLY)
    target = "hlsl" if direction == PAIR else ""
    original = Result(f, direction, "supported", into=target)
    calls = []

    def translate(text, suffix, backend, *args, **kwargs):
        assert "discard;" in text
        calls.append(backend)
        return text + "// independently translated"

    accepted = validators.Verdict(True)
    monkeypatch.setattr(runner, "translate", translate)
    monkeypatch.setattr(runner, "_validated", lambda *args: accepted)
    checked = runner._graphics_sources(original, "source", "result")
    assert checked.sources == ("source", "result")
    assert checked.companion_sources[0] == pipeline.early_discard(f)
    assert checked.companion_sources[1].endswith("// independently translated")
    assert not checked.visible_mesh
    assert (
        calls == {
            "input": ["cgl", "opengl"],
            "output": ["opengl"],
            PAIR: ["directx"],
        }[direction]
    )

    timeout = validators.Verdict(False, "interrupted", timed_out=True)
    verdicts = iter([timeout, accepted, timeout])
    monkeypatch.setattr(runner, "_validated", lambda *args: next(verdicts))
    unavailable = runner._graphics_sources(original, "source", "result")
    assert not unavailable.sources and not unavailable.companion_sources
    assert "could not verify native early discard draw" in unavailable.unrun
    assert not execution.executable(unavailable)
    failed = runner._graphics_sources(original, "source", "result")
    assert failed.outcome == "wrong" and not failed.runtime
    assert failed.validation_timeout == validators.TOOLS[target or f.language]


def _require_vulkan():
    runtime = runtimes.RUNTIMES[_RUNTIME]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires the pinned GLSL and SPIR-V compilers")
    return runtime, device


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_early_tests_require_original_color_and_depth_after_discard():
    _require_vulkan()
    row = runner.run_output(construct_feature("glsl", _EARLY), "glsl")
    native, translated = row.sources
    witness, result = row.companion_sources
    assert "discard" not in native + translated
    assert "discard" in witness and "discard" in result
    condition = "uv.x < 0.5"
    reversed_side = result.replace(condition, "uv.x > 0.5")
    last = result.replace(condition, "uv.x < 0.5 && uv.y < 0.75")
    mode_line = "layout(early_fragment_tests) in;"
    late = result.replace(mode_line, "")
    raw_late = translated.replace(mode_line, "")
    assert raw_late != translated
    wrong = translated.replace("0.0, 1.0", "0.5, 1.0")
    assert len({result, reversed_side, late, last}) == 4 and wrong != translated
    checks, devices = execution.run(
        [
            row,
            replace(row, sources=(native, wrong)),
            replace(row, companion_sources=(witness, reversed_side)),
            replace(row, companion_sources=(witness, last)),
            replace(row, sources=(native, raw_late)),
            replace(row, companion_sources=(witness, late)),
            replace(
                row,
                companion_sources=(
                    witness.replace(condition, "uv.x > 0.5"),
                    reversed_side,
                ),
            ),
            replace(row, companion_sources=()),
        ],
        _RUNTIME,
        workers=1,
    )
    assert devices == [_RUNTIME]
    clean, original, reversed_draw, corner, raw_mode, mode, damaged, missing = checks
    assert clean.runtime == _RUNTIME and clean.outcome == "supported"
    assert execution.failure(original.detail) == execution.DIVERGED
    assert "16 output words differ. The first, word 2" in original.detail
    assert execution.failure(reversed_draw.detail) == execution.DIVERGED
    assert "64 output words differ. The first, word 80" in reversed_draw.detail
    assert execution.failure(corner.detail) == execution.DIVERGED
    assert "8 output words differ. The first, word 128" in corner.detail
    # Without a discard the raw frame would be identical even with the mode lost.
    for failure in (raw_mode, mode):
        assert execution.failure(failure.detail) == execution.REBOUND
        assert "EarlyFragmentTests" in failure.detail
    assert not damaged.runtime and "its native probe diverged" in damaged.unrun
    assert not missing.runtime and "Missing early discard control" in missing.unrun


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_late_discard_leaves_the_same_colors_but_eight_different_depths(tmp_path):
    # Deliberate control outside the coverage dispatch. Both fragment shaders
    # are legal here. Only the early one is eligible for the measured probe.
    import struct

    runtime, device = _require_vulkan()
    vertex, reason = vulkan_draws._fixture(
        tmp_path / "tiles.vert", vulkan_draw.vertex()
    )
    assert vertex, reason
    shader = pipeline.early_discard(construct_feature("glsl", _EARLY))
    jobs = []
    for name, source in (
        ("early", shader),
        ("late", shader.replace("layout(early_fragment_tests) in;", "")),
    ):
        fragment, reason = vulkan_draws._fixture(tmp_path / f"{name}.frag", source)
        assert fragment, reason
        jobs.append(
            vulkan_draw.stage(
                tmp_path / name, runtime, vertex, fragment, "main", 1, depth=True
            )
        )
    for record in runtimes.execute(device, jobs, tmp_path):
        assert record["status"] == "executed", record
        assert record["runtime"] == runtime.id and runtime.expect in record["device"]
    early, late = ((job.parent / "pixels.bin").read_bytes() for job in jobs)
    assert early == vulkan_draws.expected("early-discard").tobytes()
    assert late[:256] == early[:256]
    assert late[256:] == struct.pack("<16f", *([1.0, 1.0, 0.375, 0.375] * 4))


def test_helper_flag_needs_the_original_profile_and_bool_builtin():
    for language in ("glsl", "spirv", "rust"):
        feature = construct_feature(language, _HELPER)
        assert vulkan_draws.supports(feature)
        assert not vulkan_draws.supports(replace(feature, target="other"))
        assert not vulkan_draws.supports(replace(feature, stage="vertex"))
        assert not vulkan_draws.supports(replace(feature, category="function"))
    assert not vulkan_draws.supports(construct_feature("gles", _HELPER))
    program = (
        _FRAGMENT.replace('"main" %2 %3', '"main" %2 %3 %9')
        + """OpDecorate %9 BuiltIn HelperInvocation
%10 = OpTypeBool
%11 = OpTypePointer Input %10
%9 = OpVariable %11 Input
"""
    )
    assert vulkan_draws.entry(program, _HELPER) == "main"
    for wrong in (
        _FRAGMENT,
        program.replace("HelperInvocation", "FrontFacing"),
        program.replace("OpTypeBool", "OpTypeFloat 32"),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_draws.entry(wrong, _HELPER)


def test_helper_reads_must_rejoin_before_both_derivatives():
    from tools.coverage import vulkan_derivatives as checks

    body = """%1 = OpFunction %2 None %3
%4 = OpLabel
%5 = OpLoad %6 %7
OpSelectionMerge %8 None
OpBranchConditional %5 %9 %10
%9 = OpLabel
OpBranch %8
%10 = OpLabel
OpBranch %8
%8 = OpLabel
%11 = OpPhi %12 %13 %9 %14 %10
%15 = OpDPdx %12 %11
%16 = OpDPdy %12 %11
OpReturn
OpFunctionEnd
"""
    assert checks.helper_reads(body, "%1", "%7", companion=True)
    assert not checks.helper_reads(body, "%1", "%17", companion=True)
    assert not checks.helper_reads(body, "%1", "%7", companion=False)
    assert not checks.helper_reads(
        body.replace("OpDPdy", "OpDPdx"), "%1", "%7", companion=True
    )
    nested = body.replace("%15 = OpDPdx %12 %11\n", "").replace(
        "%9 = OpLabel", "%9 = OpLabel\n%15 = OpDPdx %12 %13"
    )
    for bad in (nested, body.replace("OpBranch %8", "OpKill", 1)):
        with pytest.raises(checks.UnverifiedQuad):
            checks.helper_reads(bad, "%1", "%7", companion=True)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_helper_neighbors_are_observable_on_both_axes():
    _require_vulkan()
    row = runner.run_output(construct_feature("glsl", _HELPER), "glsl")
    raw, translated = row.sources
    native, result = row.companion_sources
    flag = "gl_HelperInvocation"
    assert all(flag in source for source in (raw, translated, native, result))
    assert "dFdx" not in raw + translated

    def swapped(source):
        return (
            source.replace("dFdx", "__axis_swap__")
            .replace("dFdy", "dFdx")
            .replace("__axis_swap__", "dFdy")
        )

    forced = result.replace(flag + ", 1.0", flag + ", 0.0")
    # A shortcut using UV alone would produce the exact expected frame.
    shortcut = result.replace(
        "(abs(dFdx(lane)) + (2.0 * abs(dFdy(lane))))", "uv.x < 0.5 ? 1.0 : 2.0"
    )
    assert len({result, forced, shortcut, swapped(result)}) == 4
    checks, devices = execution.run(
        [
            row,
            replace(row, sources=(raw, translated.replace(flag, "!" + flag))),
            replace(row, companion_sources=(native, swapped(result))),
            replace(row, companion_sources=(native, forced)),
            replace(row, companion_sources=(native, result.replace(flag, "!" + flag))),
            replace(row, companion_sources=(swapped(native), swapped(result))),
            replace(row, companion_sources=()),
            replace(row, companion_sources=(native, shortcut)),
            replace(row, sources=(raw, translated.replace(flag, "false"))),
        ],
        _RUNTIME,
        workers=1,
    )
    assert devices == [_RUNTIME]
    (
        clean,
        original,
        axes,
        constant,
        inverted,
        damaged,
        missing,
        shortcut_result,
        omitted,
    ) = checks
    assert clean.runtime == _RUNTIME and clean.outcome == "supported"
    for bad, count, first in (
        (original, 16, 2),
        (axes, 2, 83),
        (constant, 2, 83),
        (inverted, 6, 66),
    ):
        assert execution.failure(bad.detail) == execution.DIVERGED, bad
        assert f"{count} output words differ. The first, word {first}" in bad.detail
    assert not damaged.runtime and "its native probe diverged" in damaged.unrun
    assert not missing.runtime and "Missing helper lanes control" in missing.unrun
    assert (
        not shortcut_result.runtime
        and "could not confirm the requested SPIR-V" in shortcut_result.unrun
    ), shortcut_result
    assert execution.failure(omitted.detail) == execution.REBOUND
    assert "HelperInvocation" in omitted.detail


_QUERY = """OpCapability Shader
OpCapability DemoteToHelperInvocation
OpExtension "SPV_EXT_demote_to_helper_invocation"
"""
_QUERY_BODY = """%10 = OpTypeBool
%1 = OpFunction %11 None %12
%13 = OpLabel
%14 = OpFunctionCall %10 %15
OpReturn
OpFunctionEnd
%15 = OpFunction %10 None %16
%17 = OpLabel
%18 = OpIsHelperInvocationEXT %10
OpReturnValue %18
OpFunctionEnd
"""


@pytest.mark.parametrize("language", ["hlsl", "slang"])
def test_helper_query_requires_its_own_compiler_and_device_contract(language):
    feature = construct_feature(language, _HELPER)
    assert vulkan_draws.supports(feature)
    for target in ("hlsl", "spirv", "other"):
        assert not vulkan_draws.supports(replace(feature, target=target))
    text = _QUERY + _FRAGMENT + _QUERY_BODY

    def allowed(assembly):
        return vulkan_draws._supported_module(
            assembly, "", _HELPER, parameters=False, language=language
        )

    assert allowed(text)
    assert not vulkan_draws._supported_module(
        text, "", _HELPER, parameters=True, language=language
    )
    for extra in ("OpCapability Geometry\n", 'OpExtension "other"\n'):
        assert not allowed(extra + text)
    for line in _QUERY.splitlines():
        assert not allowed(text.replace(line, ""))
    assert not vulkan_draws._supported_module(
        text, "", _HELPER, parameters=False, language="glsl"
    )

    def checked(assembly):
        return vulkan_draws._fragment(assembly, _HELPER, 0, False, "", query=True)

    assert checked(text) == ("main", True)
    for bad in (
        text.replace("OpTypeBool", "OpTypeInt 32 0"),
        text.replace("OpIsHelperInvocationEXT", "OpConstantFalse"),
        text.replace(
            "OpReturnValue %18", "%19 = OpIsHelperInvocationEXT %10\nOpReturnValue %18"
        ),
    ):
        with pytest.raises(InterfaceChanged, match="OpIsHelperInvocationEXT"):
            checked(bad)
    with pytest.raises(InterfaceChanged, match="HelperInvocation"):
        vulkan_draws.entry(text, _HELPER)


def test_unproven_query_calls_and_demotions_remain_unavailable():
    from tools.coverage.vulkan_derivatives import UnverifiedQuad, helper_reads

    call = "%14 = OpFunctionCall %10 %15"
    for body in (
        _QUERY_BODY.replace(call, ""),
        _QUERY_BODY.replace(call, call + "\n%19 = OpFunctionCall %10 %15"),
        _QUERY_BODY.replace(call, "OpDemoteToHelperInvocation\n" + call),
        _QUERY_BODY.replace(call, "OpKill"),
    ):
        with pytest.raises(UnverifiedQuad):
            helper_reads(body, "%1", None, companion=False)


@pytest.mark.parametrize("language", ["hlsl", "slang"])
@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_helper_queries_keep_the_operation_and_axes(language):
    _require_vulkan()
    if not lowering.can_lower(language):
        pytest.skip(f"requires the pinned {language} compiler")
    row = runner.run_output(construct_feature(language, _HELPER), language)
    raw, translated = row.sources
    native, result = row.companion_sources
    assert all("IsHelperLane()" in text for text in (raw, translated, native, result))

    def swap(text):
        assert "ddx(" in text and "ddy(" in text
        return (
            text.replace("ddx(", "__x__(")
            .replace("ddy(", "ddx(")
            .replace("__x__(", "ddy(")
        )

    checks, devices = execution.run(
        [
            row,
            replace(row, companion_sources=(native, swap(result))),
            replace(row, sources=(raw, translated.replace("IsHelperLane()", "false"))),
            replace(row, companion_sources=(swap(native), swap(result))),
            replace(
                row,
                companion_sources=(native, result.replace("TEXCOORD0", "TEXCOORD1")),
            ),
        ],
        _RUNTIME,
        workers=1,
    )
    assert devices == [_RUNTIME]
    clean, axes, missing, reference, location = checks
    assert clean.runtime == _RUNTIME and clean.outcome == "supported"
    assert execution.failure(axes.detail) == execution.DIVERGED
    assert "2 output words differ. The first, word 83" in axes.detail
    assert execution.failure(missing.detail) == execution.REBOUND
    assert "OpIsHelperInvocationEXT" in missing.detail
    assert not reference.runtime and "its native probe diverged" in reference.unrun
    assert execution.failure(location.detail) == execution.REBOUND
    assert "TEXCOORD0" in location.detail


@pytest.mark.parametrize("name", [_EARLY, _HELPER])
def test_es_fragment_draws_require_a_pair_and_an_es_module(name):
    feature = construct_feature("gles", name)
    row = Result(feature, PAIR, "supported", into="glsl")
    assert vulkan_draws.accepts(row)
    for direction in ("input", "output"):
        assert not vulkan_draws.accepts(replace(row, direction=direction, into=""))
    for bad in (
        replace(row, into="gles"),
        replace(row, into="wgsl"),
        replace(row, partner_target="other"),
        replace(row, reference="glsl"),
        replace(row, feature=replace(feature, stage="vertex")),
        replace(row, feature=replace(feature, target="other")),
        replace(row, feature=replace(feature, extension="other")),
        replace(row, feature=replace(feature, name="point-coordinate")),
    ):
        assert not vulkan_draws.accepts(bad)
    for text, stage, profile in (
        ("gl_VertexID", "fragment", ""),
        ("", "vertex", ""),
        ("", "fragment", "other"),
    ):
        assert not vulkan_draws._lower("gles", text, profile, stage)[0]

    def accepts(source):
        return vulkan_draws._supported_module(
            "OpCapability Shader\n" + source, "", name, language="gles"
        )

    for version in (310, 320):
        assert accepts(f"OpSource ESSL {version}\n")
    for other in (
        "",
        "OpSource GLSL 460",
        "OpSource ESSL 300",
        "OpSource ESSL 310\nOpCapability Geometry",
        "OpSource ESSL 310\nOpSource GLSL 460",
    ):
        assert not accepts(other)


@pytest.mark.parametrize("name", [_EARLY, _HELPER])
@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_es_pairs_keep_the_original_shader_and_a_separate_control(name):
    from tools.coverage import pairs, probes

    _require_vulkan()
    es = construct_feature("gles", name)
    gl = construct_feature("glsl", name)
    source = pairs.run_pair(es, "gles", "glsl", gl)
    target = pairs.run_pair(gl, "glsl", "gles", es)
    raw, control = source.sources[0], source.companion_sources[0]
    translated, result = target.sources[1], target.companion_sources[1]
    assert raw == probes.build(es, "gles").source
    for text in (raw, translated, control, result):
        assert text.startswith(("#version 310 es", "#version 320 es"))
        assert "precision highp float;" in text
    if name == _EARLY:
        declaration = "layout(early_fragment_tests) in;"
        removed = translated.replace(declaration, "")
        token = "EarlyFragmentTests"
        before, after = "uv.x < 0.5", "uv.x > 0.5"
        difference = "64 output words differ. The first, word 80"
    else:
        removed = translated.replace("gl_HelperInvocation", "false")
        token = "HelperInvocation"
        before, after = "gl_HelperInvocation", "!gl_HelperInvocation"
        difference = "6 output words differ. The first, word 66"
    assert removed != translated and before in control and before in result
    checks, devices = execution.run(
        [
            source,
            target,
            replace(target, sources=(target.sources[0], removed)),
            replace(
                target,
                companion_sources=(
                    target.companion_sources[0],
                    result.replace(before, after),
                ),
            ),
            replace(
                source,
                companion_sources=(
                    control.replace(before, after),
                    source.companion_sources[1],
                ),
            ),
        ],
        _RUNTIME,
        workers=1,
    )
    assert devices == [_RUNTIME]
    forward, reverse, missing, damaged, reference = checks
    for clean in (forward, reverse):
        assert clean.runtime == _RUNTIME and clean.outcome == "supported"
    assert execution.failure(missing.detail) == execution.REBOUND
    assert token in missing.detail
    assert execution.failure(damaged.detail) == execution.DIVERGED
    assert difference in damaged.detail
    assert not reference.runtime and "its native probe diverged" in reference.unrun
