"""Check stencil writes independently of the RGBA attachment."""

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    runner,
    validators,
    vulkan_draws,
    vulkan_vertices,
)
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature

_STENCIL = """OpEntryPoint Fragment %1 "main" %2 %3 %9
OpExecutionMode %1 OriginUpperLeft
OpExecutionMode %1 StencilRefReplacingEXT
OpDecorate %2 Location 0
OpDecorate %3 Location 0
OpDecorate %9 BuiltIn FragStencilRefEXT
%4 = OpTypeFloat 32
%5 = OpTypeVector %4 2
%6 = OpTypeVector %4 4
%7 = OpTypePointer Input %5
%8 = OpTypePointer Output %6
%2 = OpVariable %7 Input
%3 = OpVariable %8 Output
%10 = OpTypeInt 32 1
%11 = OpTypePointer Output %10
%9 = OpVariable %11 Output
%12 = OpConstant %10 31
%1 = OpFunction %13 None %14
%15 = OpLabel
OpStore %9 %12
OpReturn
OpFunctionEnd
"""


def test_stencil_requires_a_written_scalar_integer_and_replacement_mode():
    name = "stencil-export"
    assert vulkan_draws.entry(_STENCIL, name) == "main"
    assert vulkan_draws.entry(_STENCIL.replace("32 1", "32 0"), name) == "main"
    with pytest.raises(
        vulkan_draws._MissingStencilMode, match="StencilRefReplacingEXT"
    ):
        vulkan_draws.entry(
            _STENCIL.replace("OpExecutionMode %1 StencilRefReplacingEXT", ""), name
        )
    for mutation in (
        _STENCIL.replace("FragStencilRefEXT", "FragDepth"),
        _STENCIL.replace("OpTypeInt 32 1", "OpTypeFloat 32"),
        _STENCIL.replace("OpTypeInt 32 1", "OpTypeInt 16 1"),
        _STENCIL.replace("OpStore %9 %12", ""),
        _STENCIL.replace("OpConstant %10 31", "OpUndef %10"),
        _STENCIL.replace("StencilRefReplacingEXT", "EarlyFragmentTests"),
        _STENCIL.replace("OpVariable %11 Output", "OpVariable %11 Input"),
    ):
        with pytest.raises(InterfaceChanged):
            vulkan_draws.entry(mutation, name)
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_draws.entry(
            _STENCIL.replace("OpLabel", "OpLabel\nOpBranchConditional %17 %18 %19"),
            name,
        )


def test_stencil_profiles_require_export_support():
    name = "stencil-export"
    shader = 'OpCapability Shader\nOpCapability StencilExportEXT\nOpExtension "SPV_EXT_shader_stencil_export"\n'
    assert vulkan_draws._supported_module(shader, "", name)
    assert not vulkan_draws._supported_module(shader, "", "fragment")
    for line in shader.splitlines(True):
        assert not vulkan_draws._supported_module(shader.replace(line, ""), "", name)
    row = Result(
        construct_feature("glsl", name),
        "input",
        "supported",
        sources=("source", "target"),
    )
    assert execution.executable(row)
    assert not execution.executable(
        replace(row, feature=replace(row.feature, language="wgsl"))
    )
    assert not execution.executable(replace(row, direction=PAIR, into="wgsl"))


def test_stencil_byte_count_neighbors_and_border_are_observable(tmp_path):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    record = {"status": "executed", "runtime": runtime.id, "device": runtime.expect}
    words = vulkan_draws.expected("stencil-export")
    assert len(words) == 80
    data = words[:64].tobytes() + bytes(words[64:].tolist())

    def check(raw):
        (tmp_path / "pixels.bin").write_bytes(raw)
        return vulkan_draws._readback(
            tmp_path / "execute.json",
            record,
            "00000-native",
            {},
            "stencil-export",
            runtime,
        )

    assert check(data)["outcome"] == "preserved"
    for wrong in (data[:256], data[:-1], data + b"0", words.tobytes()):
        assert check(wrong)["outcome"] == "harness-error"
    for index in range(16):
        wrong = bytearray(data)
        wrong[256 + index] ^= 1
        record_bad = check(wrong)
        assert record_bad["outcome"] == "diverged"
        assert (
            f"stencil pixel ({index%4}, {index//4})" in record_bad["comparison"][
                "reason"
            ]
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_one_stencil_byte_can_fail_with_all_color_words_correct():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    row = runner.run_output(construct_feature("glsl", "stencil-export"), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources

    def mutate(source, value):
        line = next(
            line for line in source.splitlines() if "gl_FragStencilRefARB =" in line
        )
        return source.replace(
            line, "    gl_FragStencilRefARB = " + value + ";" if value else ""
        )

    # Change only the active rightmost pixel in the second covered row
    # without making the actual store conditional.
    bad = "int(uv.x * 255.0) + int(uv.x * 1.25) * int(uv.y * 2.0)"
    altered = mutate(translated, bad)
    controls = [
        (native, altered),
        (native, translated.replace("vec4(uv, 0.0, 1.0)", "vec4(uv, 0.0, 0.0)")),
        (mutate(native, bad), altered),
        (native, mutate(translated, None)),
        (mutate(native, None), translated),
    ]
    checked, used = execution.run(
        [row, *(replace(row, sources=pair) for pair in controls)], runtime.id, workers=1
    )
    assert used == [runtime.id]
    good, stencil, color, both, missing, untrusted = checked
    assert good.outcome == "supported" and good.runtime == runtime.id
    assert stencil.outcome == "wrong" and "word 75" in stencil.detail, (
        stencil.unrun,
        stencil.detail,
    )
    assert color.outcome == "wrong" and "word 19" in color.detail
    assert not both.runtime and "stencil pixel (3, 2)" in both.unrun
    assert (
        missing.outcome == "wrong"
        and execution.failure(missing.detail) == execution.REBOUND
    )
    assert not untrusted.runtime and "interface-changed" in untrusted.unrun
