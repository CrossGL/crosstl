"""The buffers, constants and inputs a translation must keep for its probe to run."""

import re
import struct
import xml.etree.ElementTree as ElementTree
from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import runner as harness
from tools.coverage import (
    chart,
    execution,
    issues,
    lowering,
    probes,
    publish,
    report,
    runner,
    validators,
)
from tools.coverage.model import Feature, Param, Result, Signature, Type

from .execution_cases import (
    CALLS,
    NATIVE,
    SIN,
    constants_given,
    fake_harness,
    hlsl_result,
    metal_runs,
    supported,
)

COUNTED = """\
               OpEntryPoint GLCompute %main "main" %id %counter_var_outp
               OpName %type_ACSBuffer_counter "type.ACSBuffer.counter"
               OpName %counter_var_outp "counter.var.outp"
               OpDecorate %outp Binding 1
               OpDecorate %counter_var_outp DescriptorSet 0
               OpDecorate %counter_var_outp Binding 2
%type_ACSBuffer_counter = OpTypeStruct %int
%_ptr_Uniform_type_ACSBuffer_counter = OpTypePointer Uniform %type_ACSBuffer_counter
%counter_var_outp = OpVariable %_ptr_Uniform_type_ACSBuffer_counter Uniform
       %outp = OpVariable %_ptr_Uniform_float Uniform
"""


def test_a_counter_buffer_nothing_uses_is_left_out_of_hlsl_spirv():
    # DXC declares one for a RWStructuredBuffer a function takes; the host binds no such buffer.
    kept = lowering.without_unused_counters(COUNTED)
    assert "counter_var_outp" not in kept
    assert '"main" %id\n' in kept and "%outp Binding 1" in kept
    assert "%type_ACSBuffer_counter = OpTypeStruct" in kept


IMAGES = """\
               OpDecorate %outp Binding 0
               OpDecorate %tex Binding 0
               OpDecorate %maps Binding 4
               OpDecorate %words Binding 5
               OpDecorate %smp Binding 0
         %16 = OpTypeImage %float 2D 2 0 0 1 Unknown
         %17 = OpTypeImage %float Buffer 2 0 0 1 Rgba32f
%_arr_16_uint_2 = OpTypeArray %16 %uint_2
         %18 = OpTypeSampler
%_ptr_UniformConstant_16 = OpTypePointer UniformConstant %16
%_ptr_UniformConstant__arr = OpTypePointer UniformConstant %_arr_16_uint_2
%_ptr_UniformConstant_17 = OpTypePointer UniformConstant %17
%_ptr_UniformConstant_18 = OpTypePointer UniformConstant %18
       %outp = OpVariable %_ptr_Uniform_float Uniform
        %tex = OpVariable %_ptr_UniformConstant_16 UniformConstant
       %maps = OpVariable %_ptr_UniformConstant__arr UniformConstant
      %words = OpVariable %_ptr_UniformConstant_17 UniformConstant
        %smp = OpVariable %_ptr_UniformConstant_18 UniformConstant
"""


def test_textures_get_bindings_apart_from_the_buffers():
    # Direct3D numbers t0 and u0 apart, DXC's SPIR-V gives both binding 0.
    moved = lowering.with_image_bindings(IMAGES)
    bindings = dict(re.findall(r"OpDecorate %(\w+) Binding (\d+)", moved))
    shift = lowering.IMAGE_SHIFT
    assert bindings == {
        "outp": "0",
        "smp": "0",
        "tex": str(shift),
        "maps": str(shift + 4),
        "words": str(shift + 5),
    }


# A compute module that uses 64-bit floats and declares capabilities it does not use, as rust-gpu writes them.
OVERDECLARED = """\
; SPIR-V
; Version: 1.3
               OpCapability Shader
               OpCapability RayTracingKHR
               OpCapability Float64
               OpCapability StencilExportEXT
               OpExtension "SPV_EXT_shader_stencil_export"
               OpExtension "SPV_KHR_ray_tracing"
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
       %void = OpTypeVoid
     %double = OpTypeFloat 64
       %func = OpTypeFunction %void
       %main = OpFunction %void None %func
      %entry = OpLabel
               OpReturn
               OpFunctionEnd
"""


def _without_ray_tracing_and_stencil(source):
    return source.replace(
        '               OpExtension "SPV_KHR_ray_tracing"\n', ""
    ).replace('               OpExtension "SPV_EXT_shader_stencil_export"\n', "")


def test_rust_spirv_declares_only_the_capabilities_it_uses():
    # lavapipe will not create a pipeline from a module that declares a capability the device does not enable.
    if not (validators.command("spirv-as") and validators.command("spirv-val")):
        pytest.skip("spirv-as or spirv-val is not installed")
    kept = lowering.without_unused_capabilities(OVERDECLARED)
    assert lowering._CAPABILITY.findall(kept) == ["Shader", "Float64"]
    assert kept == _without_ray_tracing_and_stencil(OVERDECLARED).replace(
        "               OpCapability RayTracingKHR\n", ""
    ).replace("               OpCapability StencilExportEXT\n", "")


def _vulkan_probe(width):
    return (
        OVERDECLARED.replace(
            "OpCapability RayTracingKHR",
            """OpCapability RayTracingKHR
               OpCapability Geometry
               OpCapability Int64
               OpCapability VulkanMemoryModel""",
        )
        .replace(
            'OpExtension "SPV_KHR_ray_tracing"',
            '''OpExtension "SPV_KHR_ray_tracing"
               OpExtension "SPV_KHR_vulkan_memory_model"''',
        )
        .replace("Logical GLSL450", "Logical Vulkan")
        .replace("OpTypeFloat 64", f"OpTypeFloat {width}")
    )


@pytest.mark.parametrize("width", [32, 64])
def test_rust_probe_batches_only_unused_capabilities(monkeypatch, width):
    if not (validators.command("spirv-as") and validators.command("spirv-val")):
        pytest.skip("spirv-as or spirv-val is not installed")
    calls = []
    run = validators.run

    def counted(command, scratch):
        calls.append(command)
        return run(command, scratch)

    source = _vulkan_probe(width)
    monkeypatch.setattr(validators, "run", counted)
    result = lowering.without_unused_capabilities(source)
    expected = ["Shader", "VulkanMemoryModel"]
    if width == 64:
        expected.append("Float64")
    else:
        # At most four assembly and validation pairs even for a long declaration list.
        assert len(calls) <= 8
    assert lowering._CAPABILITY.findall(result) == expected
    assert lowering._CAPABILITY.sub("", result) == lowering._CAPABILITY.sub(
        "", _without_ray_tracing_and_stencil(source)
    )


@pytest.mark.parametrize("widths", [(8,), (16,), (8, 16)])
def test_narrow_integer_types_do_not_split_unrelated_capabilities(monkeypatch, widths):
    if not (validators.command("spirv-as") and validators.command("spirv-val")):
        pytest.skip("spirv-as or spirv-val is not installed")
    source = (
        _vulkan_probe(32)
        .replace(
            "OpCapability Int64",
            "OpCapability Int8\nOpCapability Int16\nOpCapability Int64",
        )
        .replace(
            "%double = OpTypeFloat 32",
            "\n".join(f"%u{w} = OpTypeInt {w} 0" for w in widths),
        )
    )
    run, calls = validators.run, []

    def counted(command, scratch):
        calls.append(command)
        return run(command, scratch)

    monkeypatch.setattr(validators, "run", counted)
    result = lowering.without_unused_capabilities(source)
    assert lowering._CAPABILITY.findall(result) == [
        "Shader",
        *(f"Int{w}" for w in widths),
        "VulkanMemoryModel",
    ]
    assert lowering._CAPABILITY.sub("", result) == lowering._CAPABILITY.sub(
        "", _without_ray_tracing_and_stencil(source)
    )
    # Original module, the memory model, one attempt per used width and the batches between them.
    assert len(calls) <= 2 * (5 + len(widths))
    missing = source.replace(f"OpCapability Int{widths[0]}\n", "")
    assert lowering.without_unused_capabilities(missing) == missing


def test_rust_width_in_a_debug_name_does_not_keep_an_unused_capability():
    if not (validators.command("spirv-as") and validators.command("spirv-val")):
        pytest.skip("spirv-as or spirv-val is not installed")
    source = (
        _vulkan_probe(32)
        .replace("OpCapability Int64", "OpCapability Int16")
        .replace(
            "%void = OpTypeVoid", 'OpName %main "OpTypeInt 16 0"\n%void = OpTypeVoid'
        )
    )
    result = lowering.without_unused_capabilities(source)
    assert lowering._CAPABILITY.findall(result) == ["Shader", "VulkanMemoryModel"]
    assert 'OpName %main "OpTypeInt 16 0"' in result


def test_rust_extensions_leave_only_with_their_last_unused_capability():
    if not (validators.command("spirv-as") and validators.command("spirv-val")):
        pytest.skip("spirv-as or spirv-val is not installed")
    # Keep ShaderClockKHR for OpReadClockKHR. Leave untouched the unrelated
    # non-semantic extension and the memory model, even on a second pass.
    source = (
        _vulkan_probe(32)
        .replace(
            "OpCapability RayTracingKHR",
            "OpCapability RayTracingKHR\n               OpCapability ShaderClockKHR",
        )
        .replace(
            'OpExtension "SPV_KHR_ray_tracing"',
            '''OpExtension "SPV_KHR_ray_tracing"
               OpExtension "SPV_KHR_non_semantic_info"
               OpExtension "SPV_KHR_shader_clock"''',
        )
        .replace(
            "%void = OpTypeVoid",
            """%uint = OpTypeInt 32 0
     %uint2 = OpTypeVector %uint 2
    %device = OpConstant %uint 1
       %void = OpTypeVoid""",
        )
        .replace(
            "OpReturn", "%time = OpReadClockKHR %uint2 %device\n               OpReturn"
        )
    )
    result = lowering.without_unused_capabilities(source)
    assert lowering._CAPABILITY.findall(result) == [
        "Shader",
        "ShaderClockKHR",
        "VulkanMemoryModel",
    ]
    assert lowering._CAPABILITY.sub("", result) == lowering._CAPABILITY.sub(
        "", _without_ray_tracing_and_stencil(source)
    )
    assert lowering.without_unused_capabilities(result) == result


def test_each_trimmed_extension_tracks_all_users_in_the_pinned_grammar():
    from tests.conformance import inventory
    from tools.coverage import rustgpu

    items = inventory.load("spirv").items
    for name, required in lowering._EXTENSION_CAPABILITIES.items():
        assert name in rustgpu.EXTENSIONS
        assert required == {
            item["name"]
            for item in items
            if item["kind"] == "Capability"
            and name in item.get("requires", {}).get("extensions", ())
        }


def test_rust_extension_shared_by_two_capabilities_survives_the_first_removal():
    declaration = 'OpExtension "SPV_KHR_ray_tracing_position_fetch"\n'
    source = "OpCapability RayQueryPositionFetchKHR\n" + declaration
    assert lowering._retire_extensions(source, {"RayTracingPositionFetchKHR"}) == source
    assert lowering._retire_extensions(declaration, {"RayQueryPositionFetchKHR"}) == ""
    assert lowering._retire_extensions(declaration, {"RayQueryKHR"}) == declaration


@pytest.mark.parametrize("invalid", ["Unknown", "Kernel"])
def test_rust_probe_preserves_invalid_original_capabilities(invalid):
    if not (validators.command("spirv-as") and validators.command("spirv-val")):
        pytest.skip("spirv-as or spirv-val is not installed")
    # The assembler rejects Unknown and the Vulkan validator rejects Kernel.
    source = _vulkan_probe(32).replace("OpCapability Int64", f"OpCapability {invalid}")
    assert lowering.without_unused_capabilities(source) == source


def test_only_rust_spirv_loses_capabilities(monkeypatch):
    monkeypatch.setattr(lowering, "lower", lambda *args, **kwargs: (OVERDECLARED, ""))
    monkeypatch.setattr(lowering, "without_unused_capabilities", lambda text: "trimmed")
    assert execution.as_spirv("rust", "") == "trimmed"
    assert execution.as_spirv("wgsl", "") == OVERDECLARED
    monkeypatch.setattr(lowering, "lower", lambda *args, **kwargs: ("", "rejected"))
    assert execution.as_spirv("rust", "") == ""
    used = COUNTED + "%7 = OpAccessChain %_ptr_Uniform_int %counter_var_outp %uint_0\n"
    assert lowering.without_unused_counters(used) == used
    plain = COUNTED.replace("type.ACSBuffer.counter", "type.other")
    assert lowering.without_unused_counters(plain) == plain


HELPER = """\
RWStructuredBuffer<float> fin : register(u0);
RWStructuredBuffer<float> outp : register(u1);
void store(RWStructuredBuffer<float> buffer, uint index, float value) {
    buffer[index] = value;%s
}
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    store(outp, id.x, fin[id.x]);
}
"""


def test_a_buffer_passed_to_a_function_keeps_the_hlsl_interface(tmp_path):
    if not lowering.can_lower("hlsl"):
        pytest.skip(f"{validators.TOOLS['hlsl']} or spirv-dis is not installed")
    from tests.conformance import interface

    path = tmp_path / "probe.spvasm"
    path.write_text(execution.as_spirv("hlsl", HELPER % ""))
    assert interface.interface(path, "spirv", 1)["bindings"] == (0, 1)
    # A translation that uses the counter needs a buffer the native probe does not bind.
    path.write_text(execution.as_spirv("hlsl", HELPER % " buffer.IncrementCounter();"))
    with pytest.raises(interface.InterfaceChanged, match=r"\[0, 1, 2\]"):
        interface.interface(path, "spirv", 1)


def test_nothing_runs_without_a_runtime(monkeypatch):
    monkeypatch.setattr(
        harness, "select_runtimes", lambda spec, targets: {t: [] for t in targets}
    )
    results = [supported()]
    assert execution.run(results) == (results, [])
    assert execution.idle(results) == ["metal"]
    # One Metal probe that ran is enough.
    assert execution.idle([*results, replace(supported(), runtime="metal-apple")]) == []
    assert execution.idle([Result(SIN, "output", "refused")]) == []


@pytest.mark.parametrize(
    "name, count", [("read-write-image", 1), ("array-of-images", 2)]
)
def test_image_updates_run_only_one_lane_and_guard_the_output(tmp_path, name, count):
    from tools.coverage import storage_writes

    feature = Feature("rust", "resource", name, None)
    assert storage_writes.image_update(replace(feature, category="function")) is None
    update = storage_writes.image_update(feature)
    assert update == (count, 0.75)
    path = tmp_path / "probe.spvasm"
    path.touch()
    data = (execution.inputs("fin"),)
    case = execution._case("native", path, "spirv", data, None, {}, 1, update=update)
    assert case.threads == case.group == case.out_count == 1
    assert case.image_update == update
    assert case.check(data, np.array([0], np.uint32))[0]
    assert not case.check(data, np.array([1], np.uint32))[0]


@pytest.mark.parametrize(
    "name, value, image_format, texel",
    [
        ("storage-image", -2.25, "rgba32f", struct.pack("<4f", *([-2.25] * 4))),
        ("integer-storage-image", 137.75, "r32ui", struct.pack("<I", 137)),
        ("unorm-storage-image", 83 / 255, "rgba8", bytes([83]) * 4),
    ],
)
def test_a_write_only_probe_stores_one_texel_and_one_output_word(
    tmp_path, name, value, image_format, texel
):
    from tools.coverage import storage_writes

    path = tmp_path / "probe.spvasm"
    path.touch()
    data = (execution.inputs("fin"),)
    feature = Feature("spirv", "resource", name, None)
    assert storage_writes.expected(replace(feature, category="function")) is None
    initial, write = storage_writes.expected(feature)
    assert write == ("2D", image_format, 0, texel)
    assert initial == value
    case = execution._case(
        "native", path, "spirv", data, None, {}, 1, storage_write=write
    )
    assert case.threads == case.group == case.out_count == 1
    assert case.storage_write == write
    assert case.check(data, np.array([0], np.uint32))[0]
    assert not case.check(data, np.array([1], np.uint32))[0]


def test_the_harness_takes_coverage_probes_as_cases(tmp_path):
    outputs = {}
    path = tmp_path / "probe.metal"
    path.write_text(NATIVE)
    case = execution._case(
        "00000-native", path, "metal", execution.inputs("fin"), None, outputs, 1
    )
    [record] = harness.run_suite(
        [case], ["metal"], ["strict"], {"metal": []}, tmp_path / "run", reference=True
    )
    assert record["case"] == "00000-native"
    assert record["runtime"].startswith("compile-only@")


@pytest.mark.skipif(not metal_runs(), reason="no Metal runtime")
def test_metal_runs_the_native_probe_against_the_translation():
    same = supported()
    other = supported(NATIVE.replace("sin(a0)", "cos(a0)"))
    outside = supported(NATIVE.replace("outp[i] = r;", "outp[i + 1024u] = r;"))
    (same, other, outside), used = execution.run([same, other, outside])
    assert used == ["metal-apple"]
    assert (same.outcome, same.runtime) == ("supported", "metal-apple")
    assert other.outcome == "wrong" and execution.DIVERGED in other.detail
    assert outside.outcome == "wrong" and "outside its output buffer" in outside.detail


def test_supported_metal_compute_results_keep_both_sources(monkeypatch):
    monkeypatch.setattr(validators, "available", lambda language, target="": True)
    monkeypatch.setattr(
        runner, "_output_verdict", lambda feature, language: (feature, None, None)
    )
    monkeypatch.setattr(runner, "translate", lambda *args: "translated metal")
    monkeypatch.setattr(
        runner, "_validated", lambda *args, **kwargs: validators.Verdict(True)
    )
    assert runner.run_output(SIN, "metal").sources == (NATIVE, "translated metal")
    assert runner.run_input(SIN, "metal").sources == (NATIVE, "translated metal")
    fragment = Feature(
        "metal", "function", "sin", SIN.signature, crossgl="sin", stage="fragment"
    )
    assert runner.run_output(fragment, "metal").sources == ()
    hlsl = hlsl_result().feature
    assert runner.run_output(hlsl, "hlsl").sources == (
        hlsl_result().sources[0],
        "translated metal",
    )


def test_the_report_names_the_runtime_and_coverage_md_says_what_ran():
    ran = Result(SIN, "output", "supported", runtime="metal-apple")
    data = report.build([ran], ["metal"], ["output"])
    [row] = [b for b in data["backends"] if b["language"] == "metal"]
    assert (row["executes"], row["runtime"], row["executed"]) == (
        True,
        "metal-apple",
        1,
    )
    assert "| 1 | 0 | 0 | 0 | 1 on metal-apple |" in publish.markdown(data)
    # Each probe that ran names its runtime, and the row counts them per runtime.
    assert row["executions"] == {"metal-apple": 1}
    assert row["features"][0]["runtime"] == "metal-apple"
    assert "execution_only" not in data
    only = report.build([ran], ["metal"], ["output"], execute=True, execution_only=True)
    assert only["execution_only"] is True
    # Measured without --execute, a language that has a runtime says so instead of claiming that none could run.
    plain = report.build([Result(SIN, "output", "supported")], ["metal"], ["output"])
    [row] = [b for b in plain["backends"] if b["language"] == "metal"]
    assert "executed" not in row and "runtime" not in row
    assert "| 1 | 0 | 0 | 0 | not run |" in publish.markdown(plain)


def test_rows_tell_executed_from_compile_only_and_from_none_ran():
    cuda = Feature("cuda", "function", "sinf", SIN.signature, crossgl="sin")
    results = [
        Result(SIN, "output", "supported"),
        Result(cuda, "output", "supported"),
    ]
    data = report.build(results, ["cuda", "metal"], ["output"], execute=True)
    rows = {b["language"]: b for b in data["backends"] if b["direction"] == "output"}
    # Metal has a runtime, so a run with --execute records that none of its probes ran.
    assert (rows["metal"]["executes"], rows["metal"]["executed"]) == (True, 0)
    assert "runtime" not in rows["metal"]
    # The conformance harness has no CUDA runtime: nvcc alone decides the row.
    assert rows["cuda"]["executes"] is False and "executed" not in rows["cuda"]
    text = publish.markdown(data)
    assert "| CUDA | output | 100.0 % | 1 | 0 | 0 | 0 | compile-only |" in text
    assert "| Metal | output | 100.0 % | 1 | 0 | 0 | 0 | 0 |" in text
    svg = ElementTree.fromstring(chart.render(data))
    texts = [t.text for t in svg.iter("{http://www.w3.org/2000/svg}text")]
    assert "compile-only" in texts and "0 executed" in texts


def test_an_execution_bug_is_reproduced_with_execute():
    detail = (
        f"on metal-apple, the translation {execution.DIVERGED}\n1 output words differ."
    )
    feature = {
        "name": "sin",
        "category": "function",
        "outcome": "wrong",
        "detail": detail,
    }
    row = {
        "language": "metal",
        "direction": "output",
        "offered": True,
        "score": 0.0,
        "counts": {"supported": 0, "refused": 0, "wrong": 1, "untested": 0},
        "features": [feature],
    }
    body = issues.bug_body(row, "cause", [feature], "CrossGL/crosstl")
    assert "--feature sin --execute" in body
    assert "but run, it does not compute what the native Metal probe computes" in body
    feature["detail"] = f"on metal-apple, the translation {execution.REBOUND}\nExpected"
    body = issues.bug_body(row, "cause", [feature], "CrossGL/crosstl")
    assert "--feature sin --execute" in body
    assert "does not bind the buffers the native Metal probe binds" in body
    feature["detail"] = f"on metal-apple, the translation {execution.REJECTED}\nerror"
    body = issues.bug_body(row, "cause", [feature], "CrossGL/crosstl")
    assert "--feature sin --execute" in body
    assert "but the runtime that runs the native Metal probe rejects it." in body
    assert not execution.found("probe.metal:3:1: error: no matching function")


@pytest.mark.parametrize(
    ("language", "via_spirv"),
    [
        ("metal", False),
        ("glsl", False),
        ("glsl", True),
        ("hlsl", True),
        ("slang", True),
        ("wgsl", True),
        ("spirv", False),
    ],
)
@pytest.mark.parametrize("names", [("fin", "iin"), ("uin", "fin", "iin")])
def test_execution_passes_one_typed_array_per_declared_input(
    monkeypatch, tmp_path, language, via_spirv, names
):
    # A non-alphabetic order catches sorting the buffers instead of preserving declarations.
    source = " ".join(names) + "\n" + " ".join(reversed(names))
    feature = Feature(language, "function", "mixed", SIN.signature)
    result = Result(feature, "output", "supported", sources=(source, source))
    assert execution.executable(result)
    assert execution.input_buffers(source) == names
    if via_spirv:
        monkeypatch.setattr(
            execution,
            "as_spirv",
            lambda language, text, **_: "; lowered without input names",
        )
    captured = []

    def run_suite(cases, *args, **kwargs):
        captured.extend(cases)
        return []

    monkeypatch.setattr(harness, "run_suite", run_suite)
    execution._execute(language, [(0, result)], {}, tmp_path, via_spirv)
    assert len(captured) == 2
    for case in captured:
        assert len(case.input_buffers) == len(names)
        for name, data in zip(names, case.input_buffers):
            np.testing.assert_array_equal(data, execution.inputs(name))
            assert data.dtype == execution.inputs(name).dtype


@pytest.mark.parametrize("language", ["metal", "glsl", "hlsl", "slang", "wgsl"])
def test_generated_mixed_scalar_probe_is_executable(language):
    feature = Feature(
        language,
        "function",
        "ldexp",
        Signature(Type("float"), (Param(Type("float")), Param(Type("int")))),
    )
    source = probes.build(feature, language).source
    assert execution.input_buffers(source) == ("fin", "iin")
    assert execution.executable(
        Result(feature, "output", "supported", sources=(source, source))
    )


def _mixed_interface(language, input_count, constants):
    """Discovery fixtures; SPIR-V needs only entry-point, binding, block and storage-buffer type declarations."""
    storage = [("float", "fin"), ("int", "iin"), ("uint", "uin")][:input_count]
    storage.append(("float", "outp"))
    if language == "metal":
        parameters = [
            f"device {kind}* {name} [[buffer({slot})]]"
            for slot, (kind, name) in enumerate(storage)
        ]
        if constants:
            parameters.append(f"constant float& scale [[buffer({input_count + 1})]]")
        return "kernel void probe(" + ", ".join(parameters) + ") {}\n"
    if language == "glsl":
        source = "#version 450\nlayout(local_size_x = 1) in;\n"
        source += "".join(
            f"layout(std430, binding = {slot}) buffer B{slot} {{ {kind} {name}[]; }};\n"
            for slot, (kind, name) in enumerate(storage)
        )
        if constants:
            source += f"layout(std140, binding = {input_count + 1}) uniform Params {{ float scale; }};\n"
        return source + "void main() {}\n"
    if language == "hlsl":
        source = "".join(
            f"RWStructuredBuffer<{kind}> {name} : register(u{slot});\n"
            for slot, (kind, name) in enumerate(storage)
        )
        if constants:
            source += (
                f"cbuffer Params : register(b{input_count + 1}) {{ float scale; }};\n"
            )
        return (
            source
            + "[numthreads(1, 1, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) {}\n"
        )
    source = (
        'OpEntryPoint GLCompute %main "main"\nOpExecutionMode %main LocalSize 1 1 1\n'
    )
    source += "".join(
        f"OpDecorate %{name} DescriptorSet 0\nOpDecorate %{name} Binding {slot}\n"
        for slot, (_, name) in enumerate(storage)
    )
    scalars = {
        "float": "OpTypeFloat 32",
        "int": "OpTypeInt 32 1",
        "uint": "OpTypeInt 32 0",
    }
    source += "".join(
        f"%{name}_scalar = {scalars[kind]}\n%{name}_array = OpTypeRuntimeArray %{name}_scalar\n"
        f"%{name}_block = OpTypeStruct %{name}_array\n"
        f"%{name}_pointer = OpTypePointer StorageBuffer %{name}_block\n"
        f"%{name} = OpVariable %{name}_pointer StorageBuffer\n"
        for kind, name in storage
    )
    if constants:
        source += (
            f"OpDecorate %params DescriptorSet 0\nOpDecorate %params Binding {input_count + 1}\n"
            "OpDecorate %Params Block\n%ptr = OpTypePointer Uniform %Params\n"
            "%params = OpVariable %ptr Uniform\n"
        )
    return source


@pytest.mark.parametrize("language", ["metal", "glsl", "spirv", "hlsl"])
@pytest.mark.parametrize("input_count", [2, 3])
@pytest.mark.parametrize("constants", [False, True])
def test_multiple_inputs_keep_binding_and_constants_checks(
    tmp_path, language, input_count, constants
):
    source = _mixed_interface(language, input_count, constants)
    native, translated = (tmp_path / name for name in ("native", "translated"))
    native.write_text(source)
    assert (
        execution.declares_constants(language, native, input_count=input_count)
        == constants
    )
    assert (
        execution.rebinding(
            language, native, native, constants, input_count=input_count
        )
        == ""
    )
    binding = {
        "metal": "buffer({})",
        "glsl": "binding = {}",
        "spirv": "Binding {}",
        "hlsl": "register(u{})",
    }[language]
    # Duplicate or moved input/output slots must fail, not silently keep the validation result.
    for old, new in ((1, 0), (1, input_count + 2), (input_count, input_count + 2)):
        translated.write_text(source.replace(binding.format(old), binding.format(new)))
        detail = execution.rebinding(
            language, native, translated, constants, input_count=input_count
        )
        assert "slots" in detail
        assert str(list(range(input_count + 1))) in detail
    native.write_text(translated.read_text())
    assert (
        execution.rebinding(
            language, native, translated, constants, input_count=input_count
        )
        == ""
    )


def test_a_specialized_workgroup_size_is_not_a_rebinding(tmp_path):
    from tests.conformance import interface

    # slangc writes LocalSizeId for a specialized workgroup size. The harness reads constant operands and has no size
    # for others, such as a specialization expression.
    source = _mixed_interface("spirv", 1, False)
    literal, specialized = (tmp_path / name for name in ("literal", "specialized"))
    literal.write_text(source)
    changed, count = re.subn(
        r"OpExecutionMode (%\w+) LocalSize \d+ \d+ \d+",
        r"OpExecutionModeId \1 LocalSizeId %one %one %one",
        source,
    )
    assert count == 1
    specialized.write_text(changed)
    assert execution.rebinding("spirv", literal, literal, False) == ""
    assert execution.rebinding("spirv", literal, specialized, False) == ""
    with pytest.raises(interface.WorkgroupSizeUnread):
        interface.interface(specialized, "spirv", 1)
    specialized.write_text(changed + "%one = OpSpecConstant %uint 1\n")
    assert interface.interface(specialized, "spirv", 1)["group"] == (1, 1, 1)


@pytest.mark.parametrize("language", ["metal", "glsl", "spirv"])
@pytest.mark.parametrize("input_count", [2, 3])
@pytest.mark.parametrize(
    "change", ["same", "binding", "drop-constants", "add-constants"]
)
def test_execution_checks_multiple_inputs_against_the_native_interface(
    monkeypatch, language, input_count, change
):
    runtime = {
        "metal": "metal-apple",
        "glsl": "opengl-llvmpipe",
        "spirv": "vulkan-lavapipe",
    }[language]
    fake_harness(
        monkeypatch, "preserved" if change == "same" else "harness-error", 0, runtime
    )
    given = constants_given(monkeypatch)
    has_constants = change != "add-constants"
    source = _mixed_interface(language, input_count, has_constants)
    translated = source
    if change == "binding":
        binding = {
            "metal": "buffer({})",
            "glsl": "binding = {}",
            "spirv": "Binding {}",
        }[language]
        translated = source.replace(
            binding.format(input_count), binding.format(input_count + 2)
        )
    elif change != "same":
        translated = _mixed_interface(language, input_count, not has_constants)
    probe = Result(
        Feature(language, "function", "mixed", SIN.signature),
        "output",
        "supported",
        sources=(source, translated),
    )
    [result], used = execution.run([probe])
    assert used == [runtime]
    assert given == dict.fromkeys(
        ("00000-native", "00000-translated"),
        execution.CONSTANTS if has_constants else None,
    )
    assert result.outcome == ("supported" if change == "same" else "wrong")
    assert result.runtime == runtime
    if change != "same":
        assert execution.REBOUND in result.detail


@pytest.mark.parametrize("language", sorted(CALLS))
def test_no_argument_calls_keep_their_declared_unused_input(language):
    name, result = CALLS[language]
    feature = Feature(language, "function", name, Signature(result, ()))
    source = probes.build(feature, language).source
    assert execution.input_buffers(source) == ("fin",)
    assert source.count("fin") == 1
    assert execution.executable(
        Result(feature, "output", "supported", sources=(source, source))
    )
