import dataclasses
import json

import pytest

from tools.coverage import lowering, probes, runner, spirv_input, validators
from tools.coverage.dialect import ProbeError
from tools.coverage.features import spirv
from tools.coverage.model import VOID, Feature, Param, Signature, Type

VEC3 = Type("float", (3,))
FABS = Feature(
    "spirv", "function", "FAbs", Signature(VEC3, (Param(VEC3),)), crossgl="abs"
)
NMIN = Feature(
    "spirv",
    "function",
    "NMin",
    Signature(VEC3, (Param(VEC3), Param(VEC3))),
    crossgl="fmin",
)
NCLAMP = Feature(
    "spirv",
    "function",
    "NClamp",
    Signature(VEC3, (Param(VEC3), Param(VEC3), Param(VEC3))),
    crossgl="fmin(fmax({}, {}), {})",
)
UVEC3 = Type("uint", (3,))
ULESS = Feature(
    "spirv",
    "function",
    "OpULessThan",
    Signature(Type("bool", (3,)), (Param(UVEC3), Param(UVEC3))),
    group="core-relational-and-logical",
    crossgl="lessThan",
    spelling="lessThan",
)
STREAM = Feature(
    "spirv",
    "function",
    "OpEmitStreamVertex",
    Signature(VOID, (Param(Type("int", ()), "const"),)),
    group="core-primitive",
    crossgl="EmitStreamVertex",
    stage="geometry",
    spelling="EmitStreamVertex",
)
needs_glslang = pytest.mark.skipif(
    not (lowering.can_lower("glsl") and validators.available("spirv")),
    reason="glslangValidator or SPIRV-Tools is missing",
)


@needs_glslang
def test_the_probe_is_the_assembly_glslang_compiles_the_glsl_probe_to():
    probe = spirv_input.build(FABS)
    assert (probe.language, probe.suffix) == ("spirv", ".spvasm")
    assert " FAbs " in probe.source
    # Disassembled with names, as a project would keep its SPIR-V assembly.
    assert "OpName %main" in probe.source
    assert validators.validate("spirv", probe.source).accepted


@needs_glslang
def test_a_nan_aware_instruction_is_renamed_from_the_one_with_its_operands():
    probe = spirv_input.build(NMIN)
    assert " NMin " in probe.source and " FMin " not in probe.source
    assert validators.validate("spirv", probe.source).accepted


@needs_glslang
def test_a_probe_must_call_the_features_own_instruction():
    # A spelling whose GLSL call glslang lowers to another instruction.
    inverse = Feature(
        "spirv",
        "function",
        "InverseSqrt",
        Signature(VEC3, (Param(VEC3),)),
        crossgl="sqrt",
    )
    with pytest.raises(
        ProbeError, match="glslang lowers sqrt to Sqrt, not InverseSqrt"
    ):
        spirv_input.build(inverse)


@needs_glslang
@pytest.mark.parametrize("name, out", [("Frexp", Type("int", (3,))), ("Modf", VEC3)])
def test_a_pointer_form_is_the_struct_forms_module_writing_the_out_variable(name, out):
    feature = Feature(
        "spirv",
        "function",
        name,
        Signature(VEC3, (Param(VEC3), Param(out, "out"))),
        crossgl=name.lower(),
    )
    probe = spirv_input.build(feature)
    assert f" {name}Struct " not in probe.source
    assert "OpCompositeExtract" not in probe.source
    (call,) = (line for line in probe.source.splitlines() if f" {name} " in line)
    assert call.split()[-1] == "%a1"
    assert validators.validate("spirv", probe.source).accepted


STRUCT_CALL = """\
         %48 = OpExtInst %ResType %1 FrexpStruct %43
         %49 = OpCompositeExtract %v3int %48 1
               OpStore %a1 %49
         %50 = OpCompositeExtract %v3float %48 0
               OpStore %r %50
"""


def test_the_pointer_form_rewrite_replaces_the_call_extracts_and_store():
    assert spirv_input._pointer_form(STRUCT_CALL, "Frexp") == (
        "         %50 = OpExtInst %v3float %1 Frexp %43 %a1\n"
        "               OpStore %r %50\n"
    )


@pytest.mark.parametrize(
    "assembly",
    [
        STRUCT_CALL + STRUCT_CALL.replace("%48", "%58"),
        STRUCT_CALL + "         %51 = OpCopyObject %ResType %48\n",
        STRUCT_CALL + "               OpStore %e %49\n",
        STRUCT_CALL.replace("OpStore %a1 %49", "OpNop"),
    ],
    ids=["two calls", "struct used again", "member 1 used again", "no store"],
)
def test_the_pointer_form_rewrite_refuses_any_other_shape(assembly):
    with pytest.raises(ProbeError, match="FrexpStruct call has an unexpected shape"):
        spirv_input._pointer_form(assembly, "Frexp")


@needs_glslang
def test_a_struct_form_is_probed_with_the_glsl_call_glslang_lowers_to_it():
    # A stored list from before the output probes may lack a signature.
    frexp = Feature("spirv", "function", "FrexpStruct", None, note="alternative")
    probe = spirv_input.build(frexp)
    assert " FrexpStruct " in probe.source
    assert validators.validate("spirv", probe.source).accepted


def _struct_result(name):
    instruction = {"opname": name, "operands": [{"kind": "IdRef"}]}
    (feature,) = spirv.parse(json.dumps({"instructions": [instruction]}), "")
    return feature


@pytest.mark.parametrize(
    "name, kind", [("FrexpStruct", "ivec2"), ("ModfStruct", "vec2")]
)
def test_a_struct_result_keeps_both_vectors_in_disjoint_lanes(name, kind):
    feature = _struct_result(name)
    source = probes.build(feature, "crossgl").source
    assert "vec2 a0 = vec2(fin[i + 0u], fin[i + 1u]);" in source
    assert f"{kind} a1;" in source
    assert f"vec2 r = {name.removesuffix('Struct').lower()}(a0, a1);" in source
    assert "outp[i] = vec4(r, vec2(a1));" in source
    assert "buffer vec4* outp;" in source


@needs_glslang
@pytest.mark.parametrize("name", ["FrexpStruct", "ModfStruct"])
def test_a_pointer_call_round_trips_but_does_not_cover_struct_output(name, monkeypatch):
    feature = _struct_result(name)
    result = runner.run_output(feature, "spirv")
    assert result.outcome == "supported", result.detail
    native = spirv_input.build(feature).source
    assert "OpTypeVector %float 4" in native
    pointer = spirv_input._pointer_form(native, name.removesuffix("Struct"))
    assert validators.validate("spirv", pointer).accepted
    assert not spirv_input.dropped(feature, pointer)
    monkeypatch.setattr(
        runner, "translate", lambda *args: pointer + f"; OpExtInst %s %1 {name} %x\n"
    )
    missing = runner.run_output(feature, "spirv")
    assert missing.outcome == "wrong"
    assert missing.detail == f"the translation does not call {name}"


@needs_glslang
def test_input_probe_end_to_end():
    result = runner.run_input(FABS, "spirv")
    assert (result.outcome, result.validator) == (
        "supported",
        "spirv-val",
    ), result.detail


def test_a_round_trip_that_drops_the_instruction_is_wrong():
    lowered = "%5 = OpExtInst %v3float %1 FMin %3 %4\n"
    assert spirv_input.dropped(NMIN, lowered) == "the round trip no longer calls NMin"
    assert spirv_input.dropped(NMIN, lowered.replace("FMin", "NMin")) == ""
    assert spirv_input.dropped(NMIN, "") == "the round trip no longer calls NMin"
    # Either encoding of modf keeps the call.
    modf = Feature("spirv", "function", "ModfStruct", None)
    assert spirv_input.dropped(modf, "%5 = OpExtInst %v3float %1 Modf %3 %4\n") == ""
    assert (
        spirv_input.dropped(modf, lowered)
        == "the round trip no longer calls ModfStruct"
    )
    loop = Feature("spirv", "control-flow", "for-loop", None)
    assert spirv_input.dropped(loop, "") == ""


def test_a_round_trip_may_write_nclamp_as_the_calls_it_is_defined_as():
    nested = (
        "%5 = OpExtInst %v3float %1 NMax %2 %3\n"
        "%6 = OpExtInst %v3float %1 NMin %5 %4\n"
    )
    assert spirv_input.dropped(NCLAMP, nested) == ""
    assert spirv_input.dropped(NCLAMP, nested.replace("NMax", "FMax")) == (
        "the round trip no longer calls NClamp"
    )


def test_a_translation_of_a_nan_aware_instruction_must_handle_nan():
    ignored = "%5 = OpExtInst %v3float %1 FMin %3 %4\n"
    assert spirv_input.ignores_nan(NMIN, ignored) == (
        "the translation calls no NMin and tests no operand for NaN"
    )
    assert spirv_input.ignores_nan(NMIN, ignored.replace("FMin", "NMin")) == ""
    tested = "%6 = OpIsNan %v3bool %3\n" + ignored
    assert spirv_input.ignores_nan(NMIN, tested) == ""
    # FMin is the instruction of FMin itself.
    fmin = Feature("spirv", "function", "FMin", NMIN.signature, crossgl="min")
    assert spirv_input.ignores_nan(fmin, ignored) == ""


def test_a_bit_test_against_the_exponent_mask_handles_nan():
    ignored = "%5 = OpExtInst %v3float %1 FMin %3 %4\n"
    constants = "%m = OpConstant %uint 2147483647\n%e = OpConstant %uint 2139095040\n"
    scalar = constants + (
        "%b = OpBitcast %uint %3\n"
        "%a = OpBitwiseAnd %uint %b %m\n"
        "%n = OpUGreaterThan %bool %a %e\n"
    )
    assert spirv_input.ignores_nan(NMIN, scalar + ignored) == ""
    splatted = constants + (
        "%b = OpBitcast %v3uint %3\n"
        "%vm = OpCompositeConstruct %v3uint %m %m %m\n"
        "%a = OpBitwiseAnd %v3uint %b %vm\n"
        "%ve = OpCompositeConstruct %v3uint %e %e %e\n"
        "%n = OpUGreaterThan %v3bool %a %ve\n"
    )
    assert spirv_input.ignores_nan(NMIN, splatted + ignored) == ""
    # Unmasked bits of a negative value always exceed the mask; a smaller bound also admits infinities.
    unmasked = scalar.replace(
        "%n = OpUGreaterThan %bool %a %e", "%n = OpUGreaterThan %bool %b %e"
    )
    smaller = scalar.replace("2139095040", "2139095039")
    for untested in (unmasked, smaller):
        assert spirv_input.ignores_nan(NMIN, untested + ignored) == (
            "the translation calls no NMin and tests no operand for NaN"
        )


def test_without_glslang_the_input_probes_are_untested(monkeypatch):
    monkeypatch.setattr(lowering, "can_lower", lambda language: False)
    result = runner.run_input(FABS, "spirv")
    assert (result.outcome, result.detail) == (
        "untested",
        "glslangValidator or spirv-dis is not installed",
    )


def test_strict_run_names_glslang_for_spirv_input(monkeypatch, capsys):
    from tools.coverage import __main__ as cli

    monkeypatch.setattr(validators, "available", lambda language: True)
    monkeypatch.setattr(lowering, "can_lower", lambda language: False)
    monkeypatch.setattr(
        validators,
        "command",
        lambda tool: () if tool == "glslangValidator" else (tool,),
    )
    argv = ["run", "--strict", "--backend", "spirv", "--direction", "input"]
    assert cli.main(argv) == 2
    assert capsys.readouterr().err.strip() == (
        "error: missing tools for spirv input (glslangValidator)"
    )


def test_strict_run_names_dxc_for_the_spirv_input_constructs_glsl_cannot_spell(
    monkeypatch, capsys
):
    from tools.coverage import __main__ as cli

    monkeypatch.setattr(validators, "available", lambda language: True)
    monkeypatch.setattr(lowering, "can_lower", lambda language: language != "hlsl")
    monkeypatch.setattr(
        validators, "command", lambda tool: () if tool == "dxc" else (tool,)
    )
    argv = ["run", "--strict", "--backend", "spirv", "--direction", "input"]
    assert cli.main(argv) == 2
    assert capsys.readouterr().err.strip() == (
        "error: missing tools for spirv input (dxc)"
    )


@needs_glslang
def test_a_core_instruction_is_probed_with_the_glsl_call_that_compiles_to_it():
    probe = spirv_input.build(ULESS)
    assert " OpULessThan " in probe.source
    assert validators.validate("spirv", probe.source).accepted
    signed = dataclasses.replace(ULESS, name="OpSLessThan")
    with pytest.raises(
        ProbeError, match="glslang does not lower lessThan to OpSLessThan"
    ):
        spirv_input.build(signed)


BOOL = Type("bool", ())
# OpSubgroupAllKHR, from SPV_KHR_subgroup_vote, means what the core OpGroupNonUniformAll means. glslang compiles
# GLSL 4.60's allInvocations to the first and GL_KHR_shader_subgroup_vote's subgroupAll to the second.
VOTE_KHR = Feature(
    "spirv",
    "function",
    "OpSubgroupAllKHR",
    Signature(BOOL, (Param(BOOL),)),
    group="core-group",
    crossgl="allInvocations",
    spelling="allInvocations",
)
VOTE = dataclasses.replace(
    VOTE_KHR,
    name="OpGroupNonUniformAll",
    group="core-non-uniform",
    crossgl="subgroupAll",
    spelling="subgroupAll",
    extension="GL_KHR_shader_subgroup_vote",
)


@needs_glslang
def test_each_vote_encoding_has_a_probe_of_its_own():
    khr, core = spirv_input.build(VOTE_KHR).source, spirv_input.build(VOTE).source
    assert " OpSubgroupAllKHR " in khr and "OpGroupNonUniformAll" not in khr
    assert " OpGroupNonUniformAll " in core and "OpSubgroupAllKHR" not in core
    assert validators.validate("spirv", khr).accepted
    assert validators.validate("spirv", core).accepted
    # The KHR instruction does not stand in for the core one in the probe.
    with pytest.raises(
        ProbeError,
        match="glslang does not lower allInvocations to OpGroupNonUniformAll",
    ):
        spirv_input.build(dataclasses.replace(VOTE, spelling="allInvocations"))


@needs_glslang
def test_lavapipe_checks_both_subgroup_vote_encodings():
    from tests.conformance import runtimes
    from tools.coverage import execution

    runtime = "vulkan-lavapipe"
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)

    legacy, core = (runner.run_input(feature, "spirv") for feature in (VOTE_KHR, VOTE))
    assert legacy.outcome == core.outcome == "supported"
    assert "OpCapability SubgroupVoteKHR" in legacy.sources[0]
    native, translated = core.sources
    # Even a module using only the core opcode can declare the KHR extension.
    capability = "OpCapability GroupNonUniformVote"
    declared = translated.replace(
        capability, capability + '\nOpExtension "SPV_KHR_subgroup_vote"', 1
    )
    wrong = translated.replace(" OpGroupNonUniformAll ", " OpGroupNonUniformAny ")
    assert len({translated, declared, wrong}) == 3
    assert "OpCapability SubgroupVoteKHR" not in declared
    assert all(
        validators.validate("spirv", text).accepted for text in (declared, wrong)
    )
    cases = [
        legacy,
        core,
        dataclasses.replace(core, sources=(native, declared)),
        dataclasses.replace(core, sources=(native, wrong)),
    ]
    checked, devices = execution.run(cases, runtime, workers=1)
    assert devices == [runtime]
    assert len(checked) == 4
    for row in checked[:3]:
        assert row.outcome == "supported" and row.runtime == runtime, row.unrun
    assert checked[-1].outcome == "wrong" and checked[-1].runtime == runtime
    assert execution.DIVERGED in checked[-1].detail


def test_a_round_trip_may_write_a_vote_in_the_other_encoding():
    body = (
        "%main = OpFunction %void None %3\n"
        "%5 = OpGroupNonUniformAll %bool %uint_3 %4\n"
        "OpFunctionEnd\n"
    )
    assert spirv_input.dropped(VOTE_KHR, body) == ""
    assert spirv_input.dropped(VOTE, body) == ""
    khr = body.replace("OpGroupNonUniformAll %bool %uint_3", "OpSubgroupAllKHR %bool")
    assert spirv_input.dropped(VOTE, khr) == ""
    assert (
        spirv_input.dropped(VOTE_KHR, body.replace("All", "Any"))
        == "the round trip no longer calls OpSubgroupAllKHR"
    )


@needs_glslang
def test_a_vertex_stream_probe_declares_the_geometry_streams_capability():
    probe = spirv_input.build(STREAM)
    assert "OpCapability GeometryStreams" in probe.source
    assert validators.validate("spirv", probe.source).accepted


def test_a_core_round_trip_must_keep_the_instruction():
    body = (
        "%main = OpFunction %void None %3\n"
        "%5 = OpULessThan %v3bool %1 %2\n"
        "OpControlBarrier %uint_2 %uint_2 %uint_264\n"
        "OpFunctionEnd\n"
    )
    assert spirv_input.dropped(ULESS, body) == ""
    assert (
        spirv_input.dropped(ULESS, body.replace("OpULessThan", "OpSLessThan"))
        == "the round trip no longer calls OpULessThan"
    )
    # Outside a function body the instruction is not called.
    assert spirv_input.dropped(ULESS, "%5 = OpULessThan %v3bool %1 %2\n")
    barrier = dataclasses.replace(ULESS, name="OpControlBarrier", group="core-barrier")
    assert spirv_input.dropped(barrier, body) == ""


def test_a_dropped_core_instruction_the_generator_never_writes_is_left_to_execution(
    monkeypatch,
):
    written = {"text": ""}
    monkeypatch.setattr(runner, "translate", lambda *args: written["text"])
    written["text"] = (
        "%main = OpFunction %void None %3\n%5 = OpULessThan %v3bool %1 %2\n"
    )
    assert not runner._encodes_otherwise(ULESS)
    written["text"] = (
        "%main = OpFunction %void None %3\n%5 = OpSLessThan %v3bool %1 %2\n"
    )
    assert runner._encodes_otherwise(ULESS)
    # Extended instructions are always judged by the call.
    assert not runner._encodes_otherwise(FABS)


POINT_MODE = Feature(
    "spirv",
    "graphics",
    "tessellation-control-point-mode",
    None,
    group="ExecutionMode.PointMode",
    stage="tessellation-control",
)
needs_dxc = pytest.mark.skipif(
    not (lowering.can_lower("hlsl") and validators.available("spirv")),
    reason="dxc or SPIRV-Tools is missing",
)


def test_a_construct_glsl_cannot_spell_is_probed_in_hlsl():
    # GLSL declares spacing, winding and point mode only on the evaluation shader; HLSL declares them on the hull
    # shader. A construct GLSL spells, and every function, stays with glslang.
    assert spirv_input.source_language(POINT_MODE) == "hlsl"
    domain = dataclasses.replace(
        POINT_MODE,
        name="tessellation-point-mode",
        stage="tessellation-evaluation",
    )
    assert spirv_input.source_language(domain) == "glsl"
    assert spirv_input.source_language(FABS) == "glsl"


def test_a_construct_neither_glsl_nor_hlsl_spells_is_probed_in_slang():
    pointer = Feature(
        "spirv", "type", "pointer-local", None, group="OpAccessChain OpStore"
    )
    assert spirv_input.source_language(pointer) == "slang"


@pytest.mark.skipif(
    not (lowering.can_lower("slang") and validators.available("spirv")),
    reason="slangc or SPIRV-Tools is missing",
)
def test_the_slang_fallback_moves_storage_buffer_pointers():
    # slangc writes Slang's pointer arithmetic as OpPtrAccessChain on storage-buffer pointers, which SPIR-V 1.5 and
    # VariablePointersStorageBuffer allow in Vulkan's logical addressing.
    probe = spirv_input.build(
        Feature("spirv", "type", "pointer-arithmetic", None, group="OpPtrAccessChain")
    )
    assert "OpCapability VariablePointersStorageBuffer" in probe.source
    assert "OpPtrAccessChain %_ptr_StorageBuffer_float" in probe.source
    # The probe is the SPIR-V a Slang project ships, without the debug information the IR row's lowering keeps.
    assert "NonSemantic.Shader.DebugInfo" not in probe.source
    assert validators.validate("spirv", probe.source).accepted


def test_the_hlsl_fallback_needs_dxc(monkeypatch):
    monkeypatch.setattr(lowering, "can_lower", lambda language: language != "hlsl")
    with pytest.raises(ProbeError, match="dxc or spirv-dis is not installed"):
        spirv_input.build(POINT_MODE)


@needs_dxc
def test_the_hlsl_fallback_is_the_assembly_dxc_compiles_the_hlsl_probe_to():
    probe = spirv_input.build(POINT_MODE)
    assert (probe.language, probe.suffix) == ("spirv", ".spvasm")
    assert "OpEntryPoint TessellationControl %main" in probe.source
    assert "OpExecutionMode %main PointMode" in probe.source
    assert validators.validate("spirv", probe.source).accepted


@needs_dxc
def test_the_hlsl_fallback_keeps_the_buffers_a_compute_probe_declares():
    # The execution harness binds the probe's buffers, so DXC must not drop one, nor declare a counter buffer the
    # probe never uses.
    probe = spirv_input.build(
        Feature(
            "spirv",
            "control-flow",
            "generic-function",
            None,
            group="OpFunctionCall OpIAdd OpFAdd",
        )
    )
    assert probe.source.count("OpDecorate %iin Binding") == 1
    assert probe.source.count("OpDecorate %outp Binding") == 1
    assert "counter" not in probe.source
    assert validators.validate("spirv", probe.source).accepted
