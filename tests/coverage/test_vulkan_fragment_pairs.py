"""A fragment cell draws the actual source and translation with their own compilers."""

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import execution, lowering, pairs, report, validators
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature


def _cell(source="wgsl", target="hlsl"):
    feature = construct_feature(source, "front-facing")
    return Result(
        feature, PAIR, "supported", into=target, sources=("native", "translation")
    )


def test_fragment_cells_need_two_distinct_supported_languages_and_no_stand_in():
    cell = _cell()
    assert execution.executable(cell)
    for other in (
        _cell(target="wgsl"),
        _cell(target="metal"),
        _cell(source="metal"),
        replace(cell, reference="hlsl"),
        replace(cell, partner_target="preview"),
        replace(cell, direction="output"),
        replace(cell, into=""),
        replace(cell, sources=()),
    ):
        assert not execution.executable(other)


def test_single_target_draw_reports_both_compilers_and_the_vertex_tool(monkeypatch):
    monkeypatch.setattr(validators, "version", lambda tool: "version of " + tool)
    cell = _cell()
    data = report.build(
        [replace(cell, runtime="vulkan-lavapipe")],
        ["hlsl"],
        [],
        execute=True,
        cells=[("wgsl", "hlsl")],
    )
    assert {
        "glslangValidator",
        "spirv-as",
        "spirv-dis",
        "spirv-val",
        "naga",
        "dxc",
    } <= data["validators"].keys()
    assert data["pairs"][0]["executions"] == {"vulkan-lavapipe": 1}
    assert not execution.vulkan_fragments.tools([cell])
    failed = replace(cell, runtime_failures={"vulkan-lavapipe": "timeout"})
    assert "glslangValidator" in execution.vulkan_fragments.tools([failed])


def test_warp_only_hlsl_row_adds_no_diagnostic_for_an_unrequested_draw():
    draw = replace(_cell("hlsl", "glsl"), direction="input", into="")
    [checked], used = execution.run([draw], "d3d12-warp")
    assert not used and not execution.idle([checked])
    assert not {"runtime", "unrun"}.intersection(report._verdict(checked))


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_a_cross_language_draw_checks_both_windings_and_the_native_oracle():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not all(
        lowering.can_lower(lang) for lang in ("hlsl", "glsl")
    ) or not validators.available("spirv"):
        pytest.skip("requires DXC, glslang and SPIR-V tools")
    feature = construct_feature("hlsl", "front-facing")
    partner = construct_feature("glsl", "front-facing")
    pair = pairs.run_pair(feature, "hlsl", "glsl", partner)
    assert pair.outcome == "supported" and pair.sources
    native, translated = pair.sources
    assert "SV_IsFrontFace" in native and "gl_FrontFacing" in translated
    wrong = translated.replace("gl_FrontFacing", "!gl_FrontFacing")
    broken = replace(pair, sources=(native, wrong))
    both = replace(
        pair, sources=(native.replace("return front ?", "return !front ?"), wrong)
    )
    expected = "layout(location = 5) in"
    assert expected in translated
    shifted = [
        replace(
            pair,
            sources=(
                native,
                translated.replace(expected, f"layout(location = {uv}) in"),
            ),
        )
        for uv in (0, 4, 6)
    ]
    changed_input = replace(
        pair, sources=(native.replace("TEXCOORD0", "TEXCOORD1"), translated)
    )
    [passed, mismatch, untrusted, unbound, *moved], used = execution.run(
        [pair, broken, both, changed_input, *shifted], runtime.id
    )
    assert used == [runtime.id]
    assert (passed.outcome, passed.runtime) == ("supported", runtime.id)
    assert (mismatch.outcome, mismatch.runtime) == ("wrong", runtime.id)
    assert execution.failure(mismatch.detail) == execution.DIVERGED
    assert "as SPIR-V from dxc and glslangValidator" in mismatch.detail
    assert not untrusted.runtime and "native probe diverged" in untrusted.unrun

    assert not unbound.runtime and "TEXCOORD0" in unbound.unrun
    assert len(moved) == 3
    assert all(execution.failure(row.detail) == execution.REBOUND for row in moved)
