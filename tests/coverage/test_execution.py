import struct
from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import runner as harness
from tools.coverage import (
    causes,
    execution,
    probes,
)
from tools.coverage.model import PAIR, Feature, Param, Result, Signature, Type

from .execution_cases import (
    NATIVE,
    REBOUND,
    SIN,
    constants_given,
    fake_harness,
    metal_runs,
    supported,
)


def test_only_supported_probes_with_matching_ordered_input_buffers_run():
    assert execution.executable(supported())
    assert not execution.executable(Result(SIN, "output", "supported"))
    assert not execution.executable(
        Result(SIN, "output", "wrong", sources=(NATIVE, NATIVE))
    )
    ldexp = Feature(
        "metal",
        "function",
        "ldexp",
        Signature(Type("float"), (Param(Type("float")), Param(Type("int")))),
    )
    two_buffers = probes.build(ldexp, "metal").source
    assert not execution.executable(supported(two_buffers))
    assert execution.executable(
        Result(SIN, "output", "supported", sources=(two_buffers, two_buffers))
    )
    reordered = (
        two_buffers.replace("fin", "temporary")
        .replace("iin", "fin")
        .replace("temporary", "iin")
    )
    assert not execution.executable(
        Result(SIN, "output", "supported", sources=(two_buffers, reordered))
    )
    assert not execution.executable(
        Result(SIN, "output", "supported", sources=("void main() {}", "void main() {}"))
    )


def _module(inputs: tuple[str, ...], named: bool) -> str:
    """A SPIR-V compute module binding one block of a runtime array per input, then the output and a uniform block."""
    scalars = {
        "fin": "OpTypeFloat 32",
        "iin": "OpTypeInt 32 1",
        "uin": "OpTypeInt 32 0",
        "half": "OpTypeFloat 16",
    }
    lines = [
        'OpEntryPoint GLCompute %main "main"',
        "OpExecutionMode %main LocalSize 1 1 1",
    ]
    for slot, name in enumerate((*inputs, "fin")):
        if named:
            lines.append(
                f'OpMemberName %block{slot} 0 "{name if slot < len(inputs) else "outp"}"'
            )
        lines += [
            f"OpDecorate %var{slot} Binding {slot}",
            f"OpDecorate %var{slot} DescriptorSet 0",
        ]
    lines.append(f"OpDecorate %params Binding {len(inputs) + 1}")
    for slot, name in enumerate((*inputs, "fin")):
        lines += [
            f"%scalar{slot} = {scalars[name]}",
            f"%array{slot} = OpTypeRuntimeArray %scalar{slot}",
            f"%block{slot} = OpTypeStruct %array{slot}",
            f"%pointer{slot} = OpTypePointer StorageBuffer %block{slot}",
            f"%var{slot} = OpVariable %pointer{slot} StorageBuffer",
        ]
    lines += [
        "%v4float = OpTypeVector %scalar0 4",
        "%Params = OpTypeStruct %v4float",
        "%params_pointer = OpTypePointer Uniform %Params",
        "%params = OpVariable %params_pointer Uniform",
    ]
    return "\n".join(lines) + "\n"


_HALF = Feature("spirv", "type", "half", None, group="Capability.Float16")
_SQUARE = _module(("fin",), False) + "%16 = OpTypeFloat 16\n%1 = OpFMul %16 %v %v\n"
_HALF_PAIR = Param(Type("half", (2,)))


@pytest.mark.parametrize(
    "feature",
    [
        replace(_HALF, language="hlsl"),
        Feature(
            "hlsl",
            "function",
            "dot2add",
            Signature(Type("float"), (_HALF_PAIR, _HALF_PAIR, Param(Type("float")))),
            group="intrinsics",
        ),
        *(
            Feature(
                "hlsl",
                "function",
                name,
                Signature(Type(kind, (2,)), (_HALF_PAIR,)),
                group="intrinsics",
            )
            for name, kind in (
                ("asfloat16", "half"),
                ("asint16", "int16"),
                ("asuint16", "uint16"),
            )
        ),
    ],
    ids=lambda feature: feature.name,
)
def test_agreeing_widened_modules_do_not_verify_the_hlsl_half_probe(
    monkeypatch, feature
):
    fake_harness(monkeypatch, "preserved", 0, "vulkan-lavapipe")
    monkeypatch.setattr(execution.lowering, "can_lower", lambda _: True)
    wide = _module(("fin",), False)
    monkeypatch.setattr(execution, "as_spirv", lambda *a, **kw: wide)
    row = Result(feature, "input", "supported", sources=("fin", "fin"))
    pair = replace(row, direction=PAIR, into="rust")
    for unchecked in execution.run([row, pair], workers=1)[0]:
        assert unchecked.outcome == "supported" and not unchecked.runtime
        assert "lacks the required 16-bit float" in unchecked.unrun


def test_an_integer_overload_does_not_require_a_half_operand(monkeypatch):
    fake_harness(monkeypatch, "preserved", 0, "vulkan-lavapipe")
    monkeypatch.setattr(execution.lowering, "can_lower", lambda _: True)
    module = _module(("uin",), False)
    monkeypatch.setattr(execution, "as_spirv", lambda *a, **kw: module)
    pair = Type("uint16", (2,))
    feature = Feature(
        "hlsl",
        "function",
        "asuint16",
        Signature(pair, (Param(pair),)),
        group="intrinsics",
    )
    row = Result(feature, "input", "supported", sources=("uin", "uin"))
    (checked,), _ = execution.run([row], workers=1)
    assert checked.runtime == "vulkan-lavapipe"


def _square_words(values):
    def half(value):
        return struct.unpack("<e", struct.pack("<e", value))[0]

    words = np.full(
        execution.THREADS * execution.WORDS, execution._UNWRITTEN, np.uint32
    )
    words[: execution.THREADS] = np.array(
        [half(half(v) ** 2) for v in values[: execution.THREADS]], np.float32
    ).view(np.uint32)
    return words


@pytest.mark.parametrize(
    "source, direction, reference, grid, shared",
    [
        ("spirv", "input", "", False, False),
        ("hlsl", "output", "", True, False),
        ("slang", "input", "", True, False),
        ("slang", "output", "", True, True),
        ("cuda", "pair", "hlsl", True, True),
        ("metal", "pair", "slang", True, True),
        ("opencl", "pair", "wgsl", False, False),
    ],
)
def test_binary16_square_uses_the_native_input_and_product_rounding(
    source, direction, reference, grid, shared
):
    result = Result(
        replace(_HALF, language=source), direction, "supported", reference=reference
    )
    values = execution.inputs("fin")
    original = values.copy()
    rounded = np.trunc(original * 256) / 256
    words = execution._half_square(result, _SQUARE, (values,))
    np.testing.assert_array_equal(words, _square_words(rounded if grid else original))
    if shared:
        original[: execution.THREADS] = rounded[: execution.THREADS]
    np.testing.assert_array_equal(values, original)


def test_only_the_native_half_square_can_validate_a_translation(monkeypatch):
    result = Result(_HALF, "input", "supported", sources=(_SQUARE, _SQUARE))
    inputs = execution.inputs("fin")
    expected = _square_words(inputs)
    widened = expected.copy()
    widened[: execution.THREADS] = (inputs[: execution.THREADS] ** 2).view(np.uint32)
    fake_harness(
        monkeypatch, "preserved", widened, "vulkan-lavapipe", native_word=expected
    )
    [wrong], _ = execution.run([result])
    assert wrong.runtime == "vulkan-lavapipe"
    assert execution.failure(wrong.detail) == execution.DIVERGED
    for source in (
        _SQUARE.replace("OpFMul", "OpFConvert"),
        _SQUARE.replace("OpFMul %16", "OpFMul %scalar0"),
        _SQUARE.replace("%scalar1 = OpTypeFloat 32", "%scalar1 = OpTypeInt 32 0"),
    ):
        [skipped], _ = execution.run([replace(result, sources=(source, source))])
        assert not skipped.runtime and "does not round through" in skipped.unrun
    fake_harness(
        monkeypatch, "preserved", widened, "vulkan-moltenvk", native_word=expected
    )
    [skipped], _ = execution.run([result])
    assert not skipped.runtime


@pytest.mark.parametrize("word", [0, execution.THREADS - 1, execution.THREADS, -1])
def test_half_square_reference_checks_the_active_lanes_and_unused_words(tmp_path, word):
    data = (execution.inputs("fin"),)
    reference = execution._half_reference(
        Result(_HALF, "output", "supported"), _SQUARE, data
    )
    path = tmp_path / "half.spvasm"
    path.write_text(_SQUARE)
    case = execution._case(
        "00000-native", path, "spirv", data, None, {}, 1, half_reference=reference
    )
    output = _square_words(data[0])
    assert case.check(data, output)[0]
    output[word] ^= np.uint32(1)
    ok, failure = case.check(data, output)
    assert not ok and f"word {word % len(output)}" in failure["reason"]


def test_spirv_inputs_are_the_storage_buffers_by_binding_and_scalar_type():
    # A SPIR-V producer may drop debug names, so a round trip without them still runs in the native probe's place.
    native = _module(("fin", "iin"), named=True)
    assert execution.input_buffers(native) == ("fin", "iin")
    assert execution.input_buffers(_module(("fin", "iin"), named=False)) == (
        "fin",
        "iin",
    )
    spirv = Feature("spirv", "function", "Ldexp", SIN.signature)

    def runs(translated: str) -> bool:
        return execution.executable(
            Result(spirv, "input", "supported", sources=(native, translated))
        )

    assert runs(_module(("fin", "iin"), named=False))
    # Swapped bindings, or a 16-bit float buffer the harness has no input for, keep the validation result.
    assert not runs(_module(("iin", "fin"), named=True))
    assert not runs(_module(("fin", "half"), named=True))
    assert not execution.executable(
        Result(spirv, "input", "supported", sources=(_module(("half",), True),) * 2)
    )


def test_a_cell_runs_a_translation_that_renames_the_probe_inputs():
    # SPIR-V input names a buffer after its variable, which glslang leaves unnamed, so the GLSL translation of a
    # SPIR-V probe reads `_` where the probe's block member is `fin`.
    spirv = Feature("spirv", "function", "Ceil", SIN.signature)
    native = _module(("fin",), named=True)
    renamed = "layout(std430, binding = 0) buffer _Buffer { float _[]; };\nvoid main() { outp[0] = _[0]; }\n"
    cell = Result(spirv, PAIR, "supported", sources=(native, renamed), into="glsl")
    assert execution.executable(cell)
    # A row keeps comparing the names in its sources, and a cell still needs a native probe with inputs to fill.
    assert not execution.executable(replace(cell, into=""))
    assert not execution.executable(
        replace(cell, sources=(_module(("half",), True), renamed))
    )
    # A cell with an end that does not lower to SPIR-V never runs, so it is not executable on renamed inputs.
    assert not execution.executable(replace(cell, into="metal"))


def test_a_cell_compares_the_inputs_its_two_modules_bind():
    native = _module(("fin", "iin"), named=True)
    assert execution.bound_inputs([native, _module(("fin", "iin"), False)]) == ""
    assert execution.bound_inputs([native, _module(("iin", "fin"), True)]) == (
        "its translation binds the inputs (iin, fin) where its native probe binds (fin, iin)"
    )
    assert execution.bound_inputs([native, _module((), True)]) == (
        "its translation binds the inputs (none) where its native probe binds (fin, iin)"
    )


def test_a_cell_runs_a_translation_that_loads_its_inputs_from_raw_words():
    # A GLSL block becomes a RWByteAddressBuffer in HLSL and Slang output, which DXC and slangc declare as an array of
    # uint. The harness fills it with the words of the native probe's input.
    native = _module(("fin", "iin"), named=True)
    assert execution.bound_inputs([native, _module(("uin", "uin"), False)]) == ""
    assert execution.bound_inputs([native, _module(("fin", "uin"), False)]) == ""
    assert execution.bound_inputs([native, _module(("uin",), False)]) == (
        "its translation binds the inputs (uin) where its native probe binds (fin, iin)"
    )
    # The other way round, a native probe that reads words says nothing about a translation that reads floats.
    assert execution.bound_inputs(
        [_module(("uin",), True), _module(("fin",), True)]
    ) == ("its translation binds the inputs (fin) where its native probe binds (uin)")


def test_a_cell_whose_lowered_translation_binds_other_inputs_does_not_run(
    monkeypatch, tmp_path
):
    modules = {"spirv": _module(("fin",), True), "glsl": _module(("iin",), True)}
    monkeypatch.setattr(
        execution, "as_spirv", lambda language, _, **__: modules[language]
    )
    spirv = Feature("spirv", "function", "Ceil", SIN.signature)
    cell = Result(
        spirv, PAIR, "supported", sources=(modules["spirv"], "glsl"), into="glsl"
    )
    assert execution._execute("spirv", [(0, cell)], {}, tmp_path, True) == (
        {},
        {
            0: (
                "its translation binds the inputs (iin) where its native probe binds (fin)"
            )
        },
    )


@pytest.mark.parametrize("source,target", [("rust", "glsl"), ("spirv", "rust")])
def test_only_the_rust_module_can_omit_a_proven_unused_input(
    monkeypatch, source, target
):
    rust = "pub fn probe(fin: &[f32], outp: &mut [f32]) { outp[0] = 1.0; }"
    kept = _module(("fin",), named=False).replace("OpDecorate %params Binding 2\n", "")
    omitted = (
        _module((), named=False)
        .replace("OpDecorate %params Binding 1\n", "")
        .replace("Binding 0", "Binding 1")
    )
    modules = {"rust": omitted, "spirv": kept, "glsl": kept}
    sources = {"rust": rust, "spirv": kept, "glsl": "glsl"}
    name = (
        "workgroup_memory_barrier_with_group_sync"
        if source == "rust"
        else "OpControlBarrier"
    )
    feature = Feature(source, "function", name, None)
    result = Result(
        feature,
        PAIR,
        "supported",
        sources=(sources[source], sources[target]),
        into=target,
    )
    fake_harness(monkeypatch, "preserved", 0, "vulkan-lavapipe")
    monkeypatch.setattr(execution.lowering, "can_lower", lambda _: True)
    monkeypatch.setattr(
        execution, "as_spirv", lambda language, *_a, **_kw: modules[language]
    )
    seen = {}
    run = harness.run_suite

    def observe(cases, *args, **kwargs):
        seen.update((case.id.split("-")[1], case.omitted_input) for case in cases)
        return run(cases, *args, **kwargs)

    monkeypatch.setattr(harness, "run_suite", observe)
    (match,), _ = execution.run([result], workers=1)
    assert match.runtime == "vulkan-lavapipe", match.unrun
    assert seen == {"native": source == "rust", "translated": target == "rust"}
    other = target if source == "rust" else source
    modules[other] += "%read = OpAccessChain %p %var0 %index\n"
    (mismatch,), _ = execution.run([result], workers=1)
    assert not mismatch.runtime and "binds the inputs" in mismatch.unrun


def test_a_missing_rust_read_must_not_look_like_an_unused_placeholder():
    retained = _module(("fin",), named=True)
    omitted = _module((), named=False)
    feature = Feature("rust", "function", "abs", SIN.signature)
    native = "fn probe(fin: &[f32], outp: &mut [f32]) { outp[0] = fin[0].abs(); }"
    result = Result(feature, PAIR, "supported", sources=(native, "glsl"), into="glsl")
    assert not execution._omitted_input(result, [omitted, retained])
    assert not execution._omitted_input(result, [retained, omitted])
    assert not execution._omitted_input(
        replace(result, reference="glsl"), [retained, omitted]
    )


def test_only_the_declared_debug_info_import_can_describe_an_unread_buffer():
    declaration = '%dbg = OpExtInstImport "NonSemantic.Shader.DebugInfo.100"'
    variable = "%fin = OpVariable %pointer StorageBuffer"
    metadata = "%rec = OpExtInst %void %dbg DebugGlobalVariable %name %type %fin %flags"
    lines = [declaration, variable, metadata]
    unused = execution.lowering.unused_buffers
    assert not unused(
        {"%fin"}, lines
    )  # A removed variable would leave a dangling debug reference.
    assert unused({"%fin"}, lines, ignore_debug=True) == {"%fin"}
    for changed in (
        [*lines, "%read = OpAccessChain %p %fin %index"],
        [declaration, variable, metadata.replace("%dbg", "%unknown")],
        [declaration, variable, metadata.replace("DebugGlobalVariable", "DebugPrintf")],
        ['%dbg = OpExtInstImport "NonSemantic.DebugPrintf"', variable, metadata],
    ):
        assert not unused({"%fin"}, changed, ignore_debug=True)


def test_slang_must_name_the_output_slot_before_the_rust_input_can_be_omitted():
    kept = _module(("fin",), named=False).replace("OpDecorate %params Binding 2\n", "")
    omitted = _module((), named=False).replace("OpDecorate %params Binding 1\n", "")
    native = "RWStructuredBuffer<float> fin;\nRWStructuredBuffer<uint> outp;"
    feature = Feature("slang", "function", "WaveGetLaneIndex", None)
    result = Result(feature, PAIR, "supported", sources=(native, "rust"), into="rust")
    assert not execution._omitted_input(result, [kept, omitted])
    pinned = native.replace("\n", "\n[[vk::binding(1, 0)]] ")
    original = replace(result, sources=(pinned, "rust"))
    assert execution._omitted_input(original, [kept, omitted]) == "translated"
    live = replace(result, sources=(pinned + "\nuint n = fin.Length;", "rust"))
    assert not execution._omitted_input(live, [kept, omitted])


def test_every_run_gets_the_same_inputs_and_small_integers():
    assert np.array_equal(execution.inputs("fin"), execution.inputs("fin"))
    for buffer, dtype in (("iin", np.int32), ("uin", np.uint32)):
        data = execution.inputs(buffer)
        assert data.dtype == dtype
        assert data.min() >= 0 and data.max() < 16
    assert len(execution.inputs("fin")) == execution.THREADS + execution.SPAN


def test_results_match_word_for_word_and_nan_matches_nan():
    words = np.array([0x3F800000, 0x7FC00000, 0xA5A5A5A5], dtype=np.uint32)
    other_nan = np.array([0x3F800000, 0x7FC00001, 0xA5A5A5A5], dtype=np.uint32)
    assert execution.difference(words, other_nan) == ""
    changed = np.array([0x3F800001, 0x7FC00000, 0], dtype=np.uint32)
    found = execution.difference(words, changed)
    assert found.startswith(execution.DIVERGED + "\n")
    assert "2 output words differ. The first, word 0, is 0x3f800001" in found
    assert "the native probe writes 0x3f800000" in found


@pytest.mark.parametrize(
    ("language", "runtime"),
    [("glsl", "opengl-llvmpipe"), ("metal", "metal-apple"), ("hlsl", "d3d12-warp")],
)
@pytest.mark.parametrize("scalar", ["int", "uint", "float"])
def test_only_a_float_output_can_ignore_nan_payloads(
    monkeypatch, language, runtime, scalar
):
    # A findLSB probe writes -1 for a zero input. Viewed as floats, -1 and -2 are both NaNs.
    kind = Type(scalar, (3,))
    feature = Feature(
        language, "function", "max", Signature(kind, (Param(kind), Param(kind)))
    )
    source = probes.build(feature, language).source
    probe = Result(feature, "input", "supported", sources=(source, source))
    fake_harness(monkeypatch, "preserved", 0xFFFFFFFE, runtime, native_word=0xFFFFFFFF)
    [result], used = execution.run([probe])
    assert used == [runtime]
    assert result.runtime == runtime
    assert result.outcome == ("supported" if scalar == "float" else "wrong")
    if scalar != "float":
        assert "0xfffffffe" in result.detail and "0xffffffff" in result.detail


def test_an_exact_integer_alternative_keeps_every_bit():
    # A Rust sum may match either the native result or the exact sum.
    native = np.array([0], dtype=np.uint32)
    exact = np.array([0xFFFFFFFF], dtype=np.uint32)
    other = np.array([0xFFFFFFFE], dtype=np.uint32)
    assert execution.difference(native, native, exact, floating=False) == ""
    assert execution.difference(native, exact, exact, floating=False) == ""
    assert execution.difference(native, other, exact, floating=False)
    assert execution.difference(native, other, exact, floating=True) == ""


@pytest.mark.parametrize(
    ("outcome", "written", "expected", "detail"),
    [
        ("preserved", 0, "supported", ""),
        (
            "preserved",
            1,
            "wrong",
            f"on metal-apple, the translation {execution.DIVERGED}",
        ),
        (
            "memory-corruption",
            0,
            "wrong",
            "on metal-apple, the translation writes outside its output buffer",
        ),
        ("driver-rejected", 0, "wrong", "on metal-apple, the translation is rejected"),
        # No evidence either way: the validation result stands.
        ("timeout", 0, "supported", ""),
        ("interface-changed", 0, "supported", ""),
    ],
)
def test_a_translation_that_computes_otherwise_is_wrong(
    monkeypatch, outcome, written, expected, detail
):
    fake_harness(monkeypatch, outcome, written)
    untouched = Result(SIN, "input", "refused", "a diagnostic")
    [result, other], used = execution.run([supported(), untouched], workers=2)
    assert used == ["metal-apple"]
    assert other == untouched
    assert result.outcome == expected
    assert result.detail.startswith(detail)
    ran = outcome in ("preserved", "memory-corruption", "driver-rejected")
    assert result.runtime == ("metal-apple" if ran else "")
    assert execution.found(result.detail) == (expected == "wrong")


def test_a_rejected_translation_quotes_the_runtime(monkeypatch):
    errors = "".join(
        f"0:{line}(1): error: '{line}' : syntax error\n" for line in range(2, 12)
    )
    message = "GLSL Compiler failed\n\ncompute_shader\n==============\n" + errors
    fake_harness(monkeypatch, "driver-rejected", 0, message=message)
    [result], _ = execution.run([supported()])
    first, _, quoted = result.detail.partition("\n")
    assert first == f"on metal-apple, the translation {execution.REJECTED}"
    assert quoted.splitlines() == [
        "GLSL Compiler failed",
        "compute_shader",
        "==============",
        "0:2(1): error: '2' : syntax error",
        "0:3(1): error: '3' : syntax error",
        "0:4(1): error: '4' : syntax error",
    ]
    # The quote follows the first line, so it does not change the result's cause or its issue.
    feature = {"name": "sin", "outcome": "wrong", "detail": result.detail}
    assert causes.diagnostic(feature) == first
    fake_harness(monkeypatch, "driver-rejected", 0, message="x" * 2000)
    [result], _ = execution.run([supported()])
    quoted = result.detail.partition("\n")[2]
    assert len(quoted) == 600 and quoted.endswith("…")


def test_rebinding_names_what_the_harness_cannot_bind(tmp_path):
    native, rebound, broken = (tmp_path / f"{name}.metal" for name in "nrb")
    native.write_text(NATIVE)
    rebound.write_text(REBOUND)
    broken.write_text("kernel void a() {}\nkernel void b() {}\n")
    assert execution.rebinding("metal", native, native, False) == ""
    assert (
        execution.rebinding("metal", native, rebound, False)
        == "Expected Metal buffer slots [0, 1], found [2, 3]"
    )
    # A native probe the harness cannot bind either is no evidence against the translation.
    assert execution.rebinding("metal", broken, rebound, False) == ""


@pytest.mark.parametrize("outcome", ["harness-error", "preserved"])
def test_a_translation_that_binds_other_resources_is_wrong(monkeypatch, outcome):
    fake_harness(monkeypatch, outcome, 0)
    [result], used = execution.run([supported(REBOUND)])
    assert used == ["metal-apple"]
    assert (result.outcome, result.runtime) == ("wrong", "metal-apple")
    assert result.detail == (
        f"on metal-apple, the translation {execution.REBOUND}\n"
        "Expected Metal buffer slots [0, 1], found [2, 3]"
    )
    assert execution.found(result.detail)


def test_a_rebound_translation_keeps_its_result_when_the_native_probe_does_not_run(
    monkeypatch,
):
    fake_harness(monkeypatch, "harness-error", 0)
    original = harness.run_suite

    def native_fails(*args, **kwargs):
        records = original(*args, **kwargs)
        return [dict(record, outcome="timeout") for record in records]

    monkeypatch.setattr(harness, "run_suite", native_fails)
    [result], _ = execution.run([supported(REBOUND)])
    assert (result.outcome, result.runtime) == ("supported", "")


# A Metal probe that scales its input by the first float of a constants block, as the uniform-buffer probe does.
SCALED = """#include <metal_stdlib>
using namespace metal;
struct Params {
    float scale;
};
kernel void probe(device float* fin [[buffer(0)]], device float* outp [[buffer(1)]],
                  uint3 id [[thread_position_in_grid]], constant Params& params [[buffer(3)]]) {
    uint i = id.x;
    outp[i] = fin[i] * params.scale;
}
"""


def test_a_probe_that_declares_a_constants_block_gets_one(monkeypatch, tmp_path):
    fake_harness(monkeypatch, "preserved", 0)
    given = constants_given(monkeypatch)
    [scaled, plain], _ = execution.run(
        [
            Result(SIN, "output", "supported", sources=(SCALED, SCALED)),
            supported(),
        ]
    )
    assert scaled.outcome == plain.outcome == "supported"
    assert given == {
        "00000-native": execution.CONSTANTS,
        "00000-translated": execution.CONSTANTS,
        "00001-native": None,
        "00001-translated": None,
    }
    # Four std140 rows whose words all differ, so a translation that reads another offset reads another value.
    words = np.frombuffer(execution.CONSTANTS, np.float32).tolist()
    assert words[:4] == [2.5, -1.75, 3.25, 0.5]
    assert len(words) == 16 and len(set(words)) == 16
    path = tmp_path / "scaled.metal"
    path.write_text(SCALED)
    assert execution.declares_constants("metal", path)
    path.write_text(NATIVE)
    assert not execution.declares_constants("metal", path)


def test_a_translation_without_the_native_constants_block_is_wrong(monkeypatch):
    fake_harness(monkeypatch, "preserved", 0)
    [result], _ = execution.run(
        [Result(SIN, "output", "supported", sources=(SCALED, NATIVE))]
    )
    assert result.outcome == "wrong"
    assert result.detail.startswith(
        f"on metal-apple, the translation {execution.REBOUND}\n"
    )
    assert "Expected one constants block" in result.detail


@pytest.mark.skipif(not metal_runs(), reason="no Metal runtime")
def test_metal_reads_the_constants_block_at_the_translation_offsets():
    shifted = SCALED.replace("float scale;", "float pad;\n    float scale;")
    (same, other), used = execution.run(
        [
            Result(SIN, "output", "supported", sources=(SCALED, SCALED)),
            Result(SIN, "output", "supported", sources=(SCALED, shifted)),
        ]
    )
    assert used == ["metal-apple"]
    assert (same.outcome, same.runtime) == ("supported", "metal-apple")
    assert other.outcome == "wrong" and execution.DIVERGED in other.detail
