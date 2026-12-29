"""Compare Slang float3 results against HLSL's packed structured buffers."""

from dataclasses import replace

import pytest

from tools.coverage import execution, lowering, pairs, validators
from tools.coverage.model import PAIR, Feature, Param, Result, Signature, Type

VECTOR = Type("float", (3,))
CROSS = Feature(
    "hlsl",
    "function",
    "cross",
    Signature(VECTOR, (Param(VECTOR), Param(VECTOR))),
    crossgl="cross",
)
SLANG = """[[vk::binding(0, 0)]] RWStructuredBuffer<float> fin : register(u0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float3, ScalarDataLayout> outp : register(u1);
"""


def _buffers(storage, layout):
    return f"""
OpDecorate %in DescriptorSet 0
OpDecorate %in Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
OpDecorate %a ArrayStride 4
OpDecorate %b ArrayStride 12
OpMemberDecorate %A 0 Offset 0
OpMemberDecorate %B 0 Offset 0
OpDecorate %A {layout}
OpDecorate %B {layout}
%f = OpTypeFloat 32
%v = OpTypeVector %f 3
%a = OpTypeRuntimeArray %f
%b = OpTypeRuntimeArray %v
%A = OpTypeStruct %a
%B = OpTypeStruct %b
%pa = OpTypePointer {storage} %A
%pb = OpTypePointer {storage} %B
%in = OpVariable %pa {storage}
%out = OpVariable %pb {storage}
"""


def test_only_an_explicit_packed_output_with_matching_compiled_layouts_qualifies():
    cell = Result(CROSS, PAIR, "supported", into="slang", sources=("native", SLANG))
    native = lowering.SCALAR_LAYOUT + _buffers("Uniform", "BufferBlock")
    translated = _buffers("StorageBuffer", "Block")
    check = execution._slang_scalar_output
    assert check(cell, [native, translated])
    for other in (
        replace(cell, reference="slang"),
        replace(cell, into="hlsl"),
        replace(cell, feature=replace(CROSS, stage="fragment")),
        replace(cell, feature=replace(CROSS, language="glsl")),
        replace(cell, sources=("native", SLANG.replace(", ScalarDataLayout", ""))),
        replace(cell, sources=("native", "/*\n" + SLANG + "*/")),
    ):
        assert not check(other, [native, translated])
    assert not check(cell, [native.replace(lowering.SCALAR_LAYOUT, ""), translated])
    for old, new in (
        ("ArrayStride 4", "ArrayStride 8"),
        ("ArrayStride 12", "ArrayStride 13"),
        ("ArrayStride 12", "ArrayStride 16"),
        ("Offset 0", "Offset 4"),
        ("Binding 1", "Binding 0"),
        ("DescriptorSet 0", "DescriptorSet 1"),
        ("OpTypeVector %f 3", "OpTypeVector %f 4"),
        ("OpTypeFloat 32", "OpTypeFloat 16"),
        ("OpTypeFloat 32", "OpTypeInt 32 1"),
    ):
        assert not check(cell, [native.replace(old, new), translated])
        assert not check(cell, [native, translated.replace(old, new)])


def test_slang_cross_preserves_the_hlsl_stride_and_result_on_vulkan():
    if not validators.available("spirv") or not all(
        lowering.can_lower(language) for language in ("hlsl", "slang")
    ):
        pytest.skip("requires DXC, slangc and SPIRV-Tools")
    from tests.conformance import runner

    device = "vulkan-lavapipe"
    if not runner.select_runtimes(device, ["spirv"])["spirv"][0][1].available:
        pytest.skip("Mesa lavapipe is not installed")
    cell = pairs.run_pair(CROSS, "hlsl", "slang", replace(CROSS, language="slang"))
    assert cell.outcome == "supported", cell.detail
    native, translated = cell.sources
    assert "cross(a0, a1)" in translated and ", ScalarDataLayout" in translated
    reversed_call = translated.replace("cross(a0, a1)", "cross(a1, a0)")
    padded = translated.replace(", ScalarDataLayout", "")
    results, used = execution.run(
        [
            replace(cell, sources=(native, shader))
            for shader in (translated, reversed_call, padded)
        ],
        runtimes=device,
        workers=1,
    )
    assert used == [device]
    good, swapped, misaligned = results
    assert good.runtime == used[0] and good.outcome == "supported", good.unrun
    for result in (swapped, misaligned):
        assert (
            result.runtime == good.runtime and result.outcome == "wrong"
        ), result.unrun
        assert execution.DIVERGED in result.detail
