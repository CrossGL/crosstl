"""Which runtime each language's probes run on: GLSL on OpenGL or Vulkan, the others as SPIR-V."""

from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import runner as harness
from tests.conformance import runtimes
from tools.coverage import execution, lanes, lowering, probes, validators
from tools.coverage.model import VOID, Feature, Result, Signature, Type

from .execution_cases import CALLS, NATIVE, SIN, fake_harness, hlsl_result


def test_glsl_runs_as_glsl_450_because_llvmpipe_implements_opengl_45():
    assert execution.runnable("glsl", "#version 460\nvoid main() {}\n") == (
        "#version 450 core\nvoid main() {}\n"
    )
    assert execution.runnable("glsl", "#version 450 core\n") == "#version 450 core\n"
    assert execution.runnable("metal", NATIVE) == NATIVE


def test_glsl_460_group_votes_run_through_arb_shader_group_vote():
    source = "#version 460\nvoid main() { bool r = allInvocationsEqual (b) || anyInvocation(c); }\n"
    assert execution.runnable("glsl", source) == (
        "#version 450 core\n#extension GL_ARB_shader_group_vote : require\n"
        "void main() { bool r = allInvocationsEqualARB (b) || anyInvocationARB(c); }\n"
    )
    # GLSL 4.50 has no unsuffixed vote functions, so a source that declares 4.50 runs as written.
    written = "#version 450 core\nvoid main() { bool r = allInvocations(b); }\n"
    assert execution.runnable("glsl", written) == written


def test_glsl_460_counter_ops_run_through_arb_shader_atomic_counter_ops():
    source = (
        "#version 460\nlayout(binding = 0) uniform atomic_uint c;\n"
        "void main() { uint r = atomicCounterAdd(c, 2u) + atomicCounterCompSwap (c, 1u, 3u);"
        " r += atomicCounterIncrement(c); }\n"
    )
    assert execution.runnable("glsl", source) == (
        "#version 450 core\n#extension GL_ARB_shader_atomic_counter_ops : require\n"
        "layout(binding = 0) uniform atomic_uint c;\n"
        "void main() { uint r = atomicCounterAddARB(c, 2u) + atomicCounterCompSwapARB (c, 1u, 3u);"
        " r += atomicCounterIncrement(c); }\n"
    )
    both = "#version 460\nvoid main() { bool r = anyInvocation(atomicCounterMax(c, 1u) > 0u); }\n"
    assert execution.runnable("glsl", both) == (
        "#version 450 core\n#extension GL_ARB_shader_group_vote : require\n"
        "#extension GL_ARB_shader_atomic_counter_ops : require\n"
        "void main() { bool r = anyInvocationARB(atomicCounterMaxARB(c, 1u) > 0u); }\n"
    )


def test_glsl_460_draw_parameters_run_through_arb_shader_draw_parameters():
    source = "#version 460\nvoid main() { int r = gl_DrawID + gl_BaseVertex + gl_BaseInstance + gl_VertexID; }\n"
    assert execution.runnable("glsl", source) == (
        "#version 450 core\n#extension GL_ARB_shader_draw_parameters : require\n"
        "void main() { int r = gl_DrawIDARB + gl_BaseVertexARB + gl_BaseInstanceARB + gl_VertexID; }\n"
    )
    # A name already spelled with the suffix keeps it.
    written = "#version 460\nvoid main() { int r = gl_DrawIDARB; }\n"
    assert "gl_DrawIDARBARB" not in execution.runnable("glsl", written)


def _glsl(declared="#version 460"):
    feature = Feature("glsl", "function", "sin", SIN.signature, crossgl="sin")
    native = probes.build(feature, "glsl").source
    assert native.startswith("#version 460\n")
    translated = native.replace("#version 460", declared, 1)
    return Result(feature, "input", "supported", sources=(native, translated))


def _opengl_then_vulkan(monkeypatch, outcomes, written=0):
    """Run GLSL on llvmpipe and SPIR-V on lavapipe, giving each probe ``outcomes[(target, role)]``, or "preserved".

    A translation that runs as SPIR-V writes ``written``. Returns the targets of the runs, in order.
    """

    class Provided:
        available = True

    on = {
        "glsl": runtimes.RUNTIMES["opengl-llvmpipe"],
        "spirv": runtimes.RUNTIMES["vulkan-lavapipe"],
    }
    monkeypatch.setattr(
        harness,
        "select_runtimes",
        lambda spec, targets: {t: [(on[t], Provided())] for t in targets},
    )
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    monkeypatch.setattr(
        execution, "as_spirv", lambda language, source, **_: f"; {language} as SPIR-V\n"
    )
    ran = []

    def run_suite(
        cases, targets, configs, selection, root, *, reference=False, environment
    ):
        [target] = targets
        ran.append(target)
        records = []
        for case in cases:
            role = case.id.split("-")[1]
            outcome = outcomes.get((target, role), "preserved")
            words = np.zeros(case.out_count, dtype=np.uint32)
            if role == "translated" and target == "spirv":
                words[:] = written
            if outcome == "preserved":
                case.check(case.inputs, words)
            records.append(
                {"case": case.id, "runtime": on[target].id, "outcome": outcome}
            )
        return records

    monkeypatch.setattr(harness, "run_suite", run_suite)
    return ran


@pytest.mark.parametrize(
    ("declared", "ran", "expected"),
    [
        # llvmpipe compiles a 4.60 translation as 4.50, so its rejection decides nothing and both run on Vulkan.
        ("#version 460", ["glsl", "spirv"], "supported"),
        ("#version 450 core", ["glsl"], "wrong"),
    ],
)
def test_a_rejected_glsl_translation_is_wrong_unless_it_declares_460(
    monkeypatch, declared, ran, expected
):
    targets = _opengl_then_vulkan(
        monkeypatch, {("glsl", "translated"): "driver-rejected"}
    )
    [result], used = execution.run([_glsl(declared)])
    assert targets == ran
    assert result.outcome == expected
    assert used == ["opengl-llvmpipe", "vulkan-lavapipe"][: len(ran)]


@pytest.mark.parametrize("rejection", ["driver-rejected", "invalid"])
@pytest.mark.parametrize(("written", "expected"), [(0, "supported"), (1, "wrong")])
def test_glsl_probes_llvmpipe_rejects_run_as_spirv_on_vulkan(
    monkeypatch, rejection, written, expected
):
    targets = _opengl_then_vulkan(monkeypatch, {("glsl", "native"): rejection}, written)
    [result], used = execution.run([_glsl()])
    assert targets == ["glsl", "spirv"]
    assert used == ["opengl-llvmpipe", "vulkan-lavapipe"]
    assert (result.outcome, result.runtime) == (expected, "vulkan-lavapipe")
    detail = f"on vulkan-lavapipe as SPIR-V from glslangValidator, the translation {execution.DIVERGED}"
    assert result.detail.startswith(detail) == (expected == "wrong")
    assert execution.found(result.detail) == (expected == "wrong")


def test_a_glsl_probe_glslang_cannot_lower_keeps_its_validation_result(monkeypatch):
    targets = _opengl_then_vulkan(monkeypatch, {("glsl", "native"): "driver-rejected"})
    monkeypatch.setattr(execution, "as_spirv", lambda language, source, **_: "")
    [result], used = execution.run([_glsl()])
    assert targets == ["glsl"]
    assert used == ["opengl-llvmpipe"]
    assert result.outcome == "supported" and not result.runtime


@pytest.mark.parametrize("selected", ["available", "opengl-llvmpipe,vulkan-lavapipe"])
def test_a_glsl_probe_llvmpipe_runs_does_not_run_again(monkeypatch, selected):
    targets = _opengl_then_vulkan(monkeypatch, {}, written=1)
    [result], used = execution.run([_glsl()], selected)
    assert targets == ["glsl"] and used == ["opengl-llvmpipe"]
    assert (result.outcome, result.runtime) == ("supported", "opengl-llvmpipe")


@pytest.mark.parametrize("written, expected", [(0, "supported"), (1, "wrong")])
@pytest.mark.parametrize(
    "runtime", ["vulkan-lavapipe", "vulkan-moltenvk", "vulkan-kosmickrisp"]
)
def test_vulkan_replay_runs_the_glsl_row_without_an_opengl_rejection(
    monkeypatch, written, expected, runtime
):
    fake_harness(monkeypatch, "preserved", written, runtime)
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    lowered = []

    def as_spirv(language, source, **_):
        lowered.append(language)
        return "; glsl as SPIR-V"

    monkeypatch.setattr(execution, "as_spirv", as_spirv)
    probe = _glsl()
    # The replay in a GLSL issue names only the runtime that measured the failure.
    [result], used = execution.run([probe], runtime)
    assert (result.outcome, result.runtime, used) == (expected, runtime, [runtime])
    assert lowered == ["glsl", "glsl"]
    if written:
        assert execution.failure(result.detail) == execution.DIVERGED
        assert "as SPIR-V from glslangValidator" in result.detail
    # Neither a missing OpenGL runtime in ordinary CI nor a missing compiler is evidence.
    lowered.clear()
    assert execution.run([probe]) == ([probe], [])
    monkeypatch.setattr(lowering, "can_lower", lambda language: False)
    assert execution.run([probe], runtime) == ([probe], [])
    assert not lowered


@pytest.mark.parametrize(
    ("translated_outcome", "written", "expected", "detail"),
    [
        ("preserved", 0, "supported", ""),
        (
            "preserved",
            1,
            "wrong",
            f"on vulkan-lavapipe as SPIR-V from dxc, the translation {execution.DIVERGED}",
        ),
        ("harness-error", 0, "supported", ""),
    ],
)
def test_hlsl_slang_and_wgsl_probes_run_as_spirv_on_vulkan(
    monkeypatch, translated_outcome, written, expected, detail
):
    fake_harness(monkeypatch, translated_outcome, written, "vulkan-lavapipe")
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    lowered = []

    def as_spirv(language, source, **_):
        lowered.append(language)
        return f"; {language} as SPIR-V\n"

    monkeypatch.setattr(execution, "as_spirv", as_spirv)
    [result], used = execution.run([hlsl_result()])
    assert lowered == ["hlsl", "hlsl"]
    assert used == ["vulkan-lavapipe"]
    assert result.outcome == expected
    assert result.detail.startswith(detail)
    assert execution.found(result.detail) == (expected == "wrong")
    # A translation that did not run leaves HLSL without a probe that ran.
    assert execution.idle([result]) == ([] if result.runtime else ["hlsl"])


@pytest.mark.parametrize(
    ("version", "expected"),
    [("", "vulkan1.1"), ("1.0", "vulkan1.1"), ("1.3", "vulkan1.1")]
    + [("1.4", "vulkan1.2"), ("1.5", "vulkan1.2"), ("1.6", "vulkan1.3")],
)
def test_spirv_runs_in_the_oldest_environment_that_takes_its_version(version, expected):
    header = f"; SPIR-V\n; Version: {version}\n" if version else ""
    assert validators.spirv_environment([f"{header}OpCapability Shader\n"]) == expected
    older = "; SPIR-V\n; Version: 1.0\n"
    assert validators.spirv_environment([older, header]) == expected


def test_slang_probes_run_in_the_environment_of_the_spirv_slangc_writes(
    monkeypatch,
):
    # slangc writes SPIR-V 1.5, which spirv-val rejects for Vulkan 1.1, so no Slang probe would ever run there.
    environments = []
    fake_harness(monkeypatch, "preserved", 0, "vulkan-lavapipe", environments)
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    versions = {"slang": "1.5", "hlsl": "1.3"}
    monkeypatch.setattr(
        execution,
        "as_spirv",
        lambda language, source, **_: f"; SPIR-V\n; Version: {versions[language]}\n",
    )
    feature = Feature("slang", "function", "sin", SIN.signature, crossgl="sin")
    native = probes.build(feature, "slang").source
    slang = Result(feature, "input", "supported", sources=(native, native))
    [result, hlsl], used = execution.run([slang, hlsl_result()], workers=1)
    assert sorted(environments) == ["vulkan1.1", "vulkan1.2"]
    assert result.runtime == hlsl.runtime == "vulkan-lavapipe"


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("written, expected", [(0, "supported"), (1, "wrong")])
def test_native_spirv_probe_and_translation_keep_their_own_versions(
    monkeypatch, direction, written, expected
):
    environments = []
    fake_harness(monkeypatch, "preserved", written, "vulkan-lavapipe", environments)
    # The SPIR-V pointer probes come from slangc, while CrossGL writes SPIR-V 1.0.
    native = "; SPIR-V\n; Version: 1.5\n; reads fin\n"
    translated = "; SPIR-V\n; Version: 1.0\n; reads fin\n"
    probe = Result(
        Feature("spirv", "type", "pointer-local", None),
        direction,
        "supported",
        sources=(native, translated),
    )
    [result], used = execution.run([probe], workers=1)
    assert environments == ["vulkan1.1", "vulkan1.2"]
    assert result.outcome == expected
    assert used == ["vulkan-lavapipe"]


def test_local_size_id_requires_maintenance4_for_modern_spirv():
    mode = "   OpExecutionModeId %main LocalSizeId %size %one %one\n"
    module = "; SPIR-V\n; Version: 1.5\n"
    assert execution._assembly_environment("spirv", module + mode) == "vulkan1.3"
    assert execution._assembly_environment("spirv", module + ";" + mode) == "vulkan1.2"
    assert (
        execution._assembly_environment("spirv", module + 'OpName %foo "LocalSizeId"')
        == "vulkan1.2"
    )
    assert execution._assembly_environment("spirv", mode) == "vulkan1.1"
    assert execution._assembly_environment("glsl", module + mode) == "vulkan1.1"


def _sine(language: str) -> Feature:
    # Rust's sine is a method of the Float trait; the other languages call a function.
    name, spelling = ("Float::sin", ".sin") if language == "rust" else ("sin", "")
    return Feature(
        language, "function", name, SIN.signature, crossgl="sin", spelling=spelling
    )


@pytest.mark.parametrize("language", sorted(execution.VIA_SPIRV))
def test_the_native_probe_runs_as_the_spirv_its_compiler_writes(language):
    """A native compute probe, lowered by its reference compiler, runs on a Vulkan runtime and computes, and a
    translation that computes the cosine instead is wrong."""
    if not lowering.can_lower(language):
        pytest.skip(f"{validators.TOOLS[language]} or spirv-dis is not installed")
    feature = _sine(language)
    native = probes.build(feature, language).source
    cosine = native.replace("sin(", "cos(")
    assert cosine != native
    probe = Result(feature, "output", "supported", sources=(native, native))
    other = Result(feature, "output", "supported", sources=(native, cosine))
    [result, wrong], used = execution.run([probe, other], workers=1)
    if not used:
        pytest.skip("no Vulkan runtime")
    assert (result.outcome, result.runtime) == ("supported", used[0])
    assert (wrong.outcome, wrong.runtime) == ("wrong", used[0])
    assert execution.found(wrong.detail)


def test_a_probe_its_compiler_cannot_lower_keeps_its_validation_result(monkeypatch):
    fake_harness(monkeypatch, "preserved", 1, "vulkan-lavapipe")
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    monkeypatch.setattr(
        execution,
        "as_spirv",
        lambda language, source, **_: "" if "CSMain" in source else ";",
    )
    probe = hlsl_result(hlsl_result().sources[0].replace("void main", "void CSMain"))
    [kept], _ = execution.run([probe])
    assert kept == replace(
        probe,
        unrun="on vulkan-lavapipe, dxc writes no SPIR-V for it\nMissing SPIR-V: translated",
    )
    # With no compiler to lower HLSL, no runtime was there to run it, so it gives no reason.
    monkeypatch.setattr(lowering, "can_lower", lambda language: False)
    assert execution.run([hlsl_result()]) == ([hlsl_result()], [])
    assert execution.idle([hlsl_result()]) == ["hlsl"]


@pytest.mark.parametrize("language", ["hlsl", "spirv"])
def test_a_probe_that_rounds_through_16_bit_floats_keeps_its_validation_result(
    monkeypatch, language
):
    # lavapipe drops a float-to-half-to-float round trip, so such a native probe is no reference.
    fake_harness(monkeypatch, "preserved", 1, "vulkan-lavapipe")
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    half = "%half = OpTypeFloat 16\n; reads fin\n"
    single = "%float = OpTypeFloat 32\n; reads fin\n"
    feature = Feature(language, "function", "asfloat16", SIN.signature)
    for source, outcome in ((half, "supported"), (single, "wrong")):
        monkeypatch.setattr(execution, "as_spirv", lambda language, text, **_: source)
        probe = Result(feature, "output", "supported", sources=(source, source))
        assert execution.run([probe])[0][0].outcome == outcome


@pytest.mark.parametrize("instruction", ["OpReadClockKHR", "OpTypeRayQueryKHR"])
def test_a_probe_that_reads_a_clock_or_a_ray_query_keeps_its_validation_result(
    monkeypatch, instruction
):
    # Neither a clock nor a ray query the harness never initializes gives two runs the same result.
    fake_harness(monkeypatch, "preserved", 1, "vulkan-lavapipe")
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    feature = Feature("slang", "function", "clockARB", Signature(Type("uint"), ()))
    for source, outcome in ((f"%1 = {instruction}\n", "supported"), ("", "wrong")):
        source += "; declares fin\n"
        monkeypatch.setattr(execution, "as_spirv", lambda language, text, **_: source)
        probe = Result(feature, "input", "supported", sources=(source, source))
        assert execution.run([probe])[0][0].outcome == outcome


@pytest.mark.parametrize("aborts", ["native", "translated"])
def test_shader_abort_is_validated_without_submitting_the_shader(monkeypatch, aborts):
    fake_harness(monkeypatch, "preserved", 1, "vulkan-lavapipe")
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    monkeypatch.setattr(
        harness,
        "run_suite",
        lambda *_args, **_kwargs: pytest.fail("submitted an abort shader"),
    )

    def assembly(language, text, **_):
        return (
            "  OpAbortKHR %message %value\n"
            if text.startswith(aborts)
            else "OpReturn\n"
        )

    monkeypatch.setattr(execution, "as_spirv", assembly)
    feature = Feature("slang", "function", "abort", Signature(VOID, ()))
    probe = Result(
        feature, "input", "supported", sources=("native fin", "translated fin")
    )
    (result,), _ = execution.run([probe])
    assert result.outcome == "supported"
    assert not result.runtime
    assert "OpAbortKHR" in result.unrun


@pytest.mark.parametrize("language", sorted(execution.VIA_SPIRV))
def test_the_reference_compiler_keeps_the_harness_interface(tmp_path, language):
    if not lowering.can_lower(language):
        pytest.skip(f"{validators.TOOLS[language]} or spirv-dis is not installed")
    from tests.conformance import interface

    feature = _sine(language)
    name, result = CALLS[language]
    call = Feature(language, "function", name, Signature(result, ()))
    path = tmp_path / "probe.spvasm"
    for probe in (feature, call):
        source = probes.build(probe, language).source
        path.write_text(execution.as_spirv(language, source))
        if probe is call and language == "rust":
            # rust-gpu leaves out the input the call's probe never reads and has no option to keep it, so the
            # harness cannot bind that probe, which keeps its validation result.
            with pytest.raises(interface.InterfaceChanged, match=r"found \[1\]"):
                interface.interface(path, "spirv", 1)
            continue
        found = interface.interface(path, "spirv", 1)
        # A probe whose lanes cooperate, such as WaveGetLaneIndex, runs one workgroup of execution.THREADS lanes.
        width = execution.THREADS if lanes.cooperative(probe) else 1
        assert found["bindings"] == (0, 1) and found["group"] == (width, 1, 1)
    source = probes.build(feature, language).source
    if language == "hlsl":
        renamed = source.replace("void main", "void CSMain")
        path.write_text(execution.as_spirv(language, renamed))
        assert interface.interface(path, "spirv", 1)["entry"] == "CSMain"
    assert execution.as_spirv(language, "not a shader") == ""


@pytest.mark.parametrize(
    ("translated_outcome", "written", "expected", "detail"),
    [
        ("preserved", 0, "supported", ""),
        (
            "preserved",
            1,
            "wrong",
            f"on d3d12-warp, the translation {execution.DIVERGED}",
        ),
    ],
)
def test_hlsl_probes_run_as_hlsl_where_d3d12_warp_is_selected(
    monkeypatch, translated_outcome, written, expected, detail
):
    fake_harness(monkeypatch, translated_outcome, written, "d3d12-warp")
    lowered, sources = [], []
    monkeypatch.setattr(
        execution, "as_spirv", lambda language, source, **_: lowered.append(language)
    )
    original = harness.run_suite

    def run_suite(cases, *args, **kwargs):
        sources.extend(case.src.suffix for case in cases)
        return original(cases, *args, **kwargs)

    monkeypatch.setattr(harness, "run_suite", run_suite)
    [result], used = execution.run([hlsl_result()], "d3d12-warp")
    assert lowered == [] and sources == [".hlsl", ".hlsl"]
    assert used == ["d3d12-warp"] and result.runtime == "d3d12-warp"
    assert result.outcome == expected
    assert result.detail.startswith(detail)
    assert "as SPIR-V" not in result.detail


def test_hlsl_probes_run_as_spirv_where_no_hlsl_runtime_is_selected(monkeypatch):
    # The harness offers d3d12-warp for HLSL, but this host cannot provide it, so the probes run on lavapipe.
    class Provision:
        def __init__(self, available):
            self.available = available

    on = {
        "hlsl": runtimes.RUNTIMES["d3d12-warp"],
        "spirv": runtimes.RUNTIMES["vulkan-lavapipe"],
    }
    monkeypatch.setattr(
        harness,
        "select_runtimes",
        lambda spec, targets: {t: [(on[t], Provision(t == "spirv"))] for t in targets},
    )
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    monkeypatch.setattr(
        execution, "as_spirv", lambda language, source, **_: f"; {language} as SPIR-V\n"
    )

    def run_suite(cases, targets, *args, **kwargs):
        assert targets == ["spirv"]
        for case in cases:
            case.check(case.inputs, np.zeros(case.out_count, dtype=np.uint32))
        return [
            {"case": c.id, "runtime": "vulkan-lavapipe", "outcome": "preserved"}
            for c in cases
        ]

    monkeypatch.setattr(harness, "run_suite", run_suite)
    [result], used = execution.run([hlsl_result()])
    assert used == ["vulkan-lavapipe"] and result.outcome == "supported"


def test_an_hlsl_ray_query_probe_keeps_its_validation_result_on_d3d12(monkeypatch):
    fake_harness(monkeypatch, "preserved", 1, "d3d12-warp")
    native = hlsl_result().sources[0]
    query = native.replace("void main", "RayQuery<RAY_FLAG_NONE> q;\nvoid main", 1)
    [result], used = execution.run([hlsl_result(query)], "d3d12-warp")
    assert (result.outcome, result.runtime) == ("supported", "")
    assert (
        result.unrun
        == "on d3d12-warp, it reads a ray query, which no second run repeats"
    )


def test_a_probe_the_runtime_would_not_compile_says_why_it_did_not_run(monkeypatch):
    # A probe that needs a later shader model than the harness compiles for: DXC refuses the native probe.
    fake_harness(monkeypatch, "preserved", 0, "d3d12-warp")
    original = harness.run_suite

    def run_suite(cases, *args, **kwargs):
        records = original(cases, *args, **kwargs)
        for record in records:
            if record["case"].endswith("-native"):
                record["outcome"] = "invalid"
                record["execution"] = {
                    "message": "error: opcode 'WaveSize' needs shader model 6.6\n"
                }
        return records

    monkeypatch.setattr(harness, "run_suite", run_suite)
    [result], _ = execution.run([hlsl_result()], "d3d12-warp")
    assert (result.outcome, result.runtime) == ("supported", "")
    assert result.unrun == (
        "on d3d12-warp, its native probe did not run (invalid)\n"
        "error: opcode 'WaveSize' needs shader model 6.6"
    )


def _native_records(monkeypatch, **fields):
    """Make every native record the harness returns carry ``fields`` instead of an execution."""
    original = harness.run_suite

    def run_suite(cases, *args, **kwargs):
        records = original(cases, *args, **kwargs)
        for record in records:
            if record["case"].endswith("-native"):
                record.pop("execution", None)
                record.update(fields)
        return records

    monkeypatch.setattr(harness, "run_suite", run_suite)


def test_a_harness_error_quotes_the_harness_message(monkeypatch):
    fake_harness(monkeypatch, "preserved", 0, "d3d12-warp")
    _native_records(
        monkeypatch,
        outcome="harness-error",
        message="resource 'B1' has no binding the D3D12 root signature can take",
    )
    [result], _ = execution.run([hlsl_result()], "d3d12-warp")
    assert result.unrun == (
        "on d3d12-warp, its native probe did not run (harness-error)\n"
        "resource 'B1' has no binding the D3D12 root signature can take"
    )


def test_a_probe_the_validator_rejected_quotes_the_failed_step(monkeypatch):
    fake_harness(monkeypatch, "preserved", 0, "d3d12-warp")
    _native_records(
        monkeypatch,
        outcome="invalid",
        validation=[
            {"command": ["dxc"], "status": "accepted", "returncode": 0, "log": ""},
            {
                "command": ["dxv"],
                "status": "rejected",
                "returncode": 1,
                "log": (
                    "error: validation failed\nInstructions should not read uninitialized value.\n"
                ),
            },
        ],
    )
    [result], _ = execution.run([hlsl_result()], "d3d12-warp")
    assert result.unrun == (
        "on d3d12-warp, its native probe did not run (invalid)\n"
        "error: validation failed\nInstructions should not read uninitialized value."
    )


def test_a_translation_the_runtime_skipped_says_why_it_did_not_run(monkeypatch):
    fake_harness(
        monkeypatch, "skipped", 0, "d3d12-warp", message="needs 64-bit atomics"
    )
    [result], _ = execution.run([hlsl_result()], "d3d12-warp")
    assert (result.outcome, result.runtime) == ("supported", "")
    assert (
        result.unrun
        == "on d3d12-warp, the translation did not run (skipped)\nneeds 64-bit atomics"
    )


def test_a_probe_that_ran_has_no_reason(monkeypatch):
    fake_harness(monkeypatch, "preserved", 0, "d3d12-warp")
    [result], _ = execution.run([hlsl_result()], "d3d12-warp")
    assert (result.runtime, result.unrun) == ("d3d12-warp", "")


def test_the_coverage_hlsl_probes_keep_the_harness_hlsl_interface(tmp_path):
    from tests.conformance import interface

    name, result = CALLS["hlsl"]
    path = tmp_path / "probe.hlsl"
    for probe in (
        _sine("hlsl"),
        Feature("hlsl", "function", name, Signature(result, ())),
    ):
        source = probes.build(probe, "hlsl").source
        path.write_text(source)
        found = interface.interface(path, "hlsl", 1)
        assert found["entry"] == validators.hlsl_entry(source, "compute")
        assert found["bindings"] == (0, 1)
