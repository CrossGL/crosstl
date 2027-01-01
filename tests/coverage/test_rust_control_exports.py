"""Runtime evidence for literal-level Rust control exports to HLSL and Slang."""

import os
import re
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import (
    execution,
    lowering,
    pairs,
    probes,
    runner,
    validators,
    vulkan_control,
    vulkan_draws,
)
from tools.coverage.vulkan_vertices import IndirectOutput

from .construct_grammar import construct_feature


@pytest.mark.parametrize("target", ("hlsl", "slang"))
def test_export_requires_a_complete_one_element_inner_array(tmp_path, target):
    if not validators.available("spirv") or not lowering.can_lower(target):
        pytest.skip("requires the hull compiler and SPIR-V tools")
    name = vulkan_control.CCW
    native = probes.build(construct_feature("rust", name), "rust").source

    def compile_export(source, label):
        shader = runner.translate(source, ".rs", runner.OUTPUT_BACKENDS[target], "rust")
        assert vulkan_control.semantics(shader, name, indexed_export=True)
        assert not vulkan_control.semantics(shader, name)
        return vulkan_draws._module(
            tmp_path / label, target, shader, name, 0, "", origin="rust"
        )

    module, issue = compile_export(native, "direct")
    assert module, issue
    text = (tmp_path / "direct" / "checked.spvasm").read_text()

    def entry(code):
        return vulkan_control.entry(code, name, target, origin="rust")

    assert entry(text) == module.symbol
    with pytest.raises(IndirectOutput):
        vulkan_control.entry(text, name, target, origin=target)
    scalar = re.search(r"(%\w+) = OpTypeFloat 32", text)[1]
    one = set(re.findall(r"(%\w+) = OpConstant %\w+ 1$", text, re.M))
    (inner,) = (
        arr
        for arr, n in re.findall(rf"(%\w+) = OpTypeArray {scalar} (%\w+)$", text, re.M)
        if n in one
    )
    pointer = re.search(rf"(%\w+) = OpTypePointer Function {inner}$", text, re.M)[1]
    field = re.search(rf"(%\w+) = OpAccessChain {pointer} ", text)[1]
    slot = re.search(rf"(%\w+) = OpAccessChain %\w+ {field} %\w+$", text, re.M)[1]
    store = re.search(rf"^ *OpStore {slot} %\w+$", text, re.M)[0]
    for change in ("", store + "\n" + store):
        with pytest.raises(IndirectOutput):
            entry(text.replace(store, change))
    if target == "slang":
        zero = re.search(rf"(%\w+) = OpConstant {scalar} 0$", text, re.M)[1]
        padding = re.search(rf"OpCompositeConstruct %\w+ (%\w+) {zero}$", text, re.M)
        with pytest.raises(IndirectOutput):
            entry(text.replace(padding[0], padding[0].replace(zero, padding[1])))

    # The same shader with a different guard still uses patch replay.
    # Its additional helper calls must stay out of the runtime.
    replay = native.replace("if id == 0", "if id == 1")
    assert replay != native
    unproven, reason = compile_export(replay, "replay")
    assert unproven is None and reason["outcome"] == "unavailable"


@pytest.mark.skipif(
    os.getenv("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "target,name", [("hlsl", vulkan_control.EVEN), ("slang", vulkan_control.POINTS)]
)
def test_rust_control_export_keeps_raw_levels_and_point_bindings(target, name):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not validators.available("rust") or not all(
        lowering.can_lower(lang) for lang in ("glsl", target)
    ):
        pytest.skip("requires rust-gpu, glslang and the hull compiler")
    row = pairs.run_pair(
        construct_feature("rust", name), "rust", target, construct_feature(target, name)
    )
    assert row.outcome == "supported" and row.sources
    native, generated = row.sources
    rebinding = generated.replace("TEXCOORD0", "TEXCOORD1", 1)
    half = generated.replace("tessLevelInner[0] = 1.0", "tessLevelInner[0] = 0.5")
    scale = generated.replace("* 2.0", "* 3.0")
    wrong = native.replace("* 2.0", "* 3.0")
    assert len({generated, rebinding, half, scale}) == 4 and wrong != native
    cases = ((native, rebinding), (native, half), (native, scale), (wrong, scale))
    checked, devices = execution.run(
        [row, *(replace(row, sources=s) for s in cases)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    good, changed, levels, points, both = checked
    assert good.runtime == runtime.id and good.outcome == "supported"
    assert (
        changed.outcome == "wrong"
        and execution.failure(changed.detail) == execution.REBOUND
    )
    for invalid in (levels, points):
        assert (
            invalid.outcome == "wrong"
            and execution.failure(invalid.detail) == execution.DIVERGED
        )
    assert not both.runtime and "native probe diverged" in both.unrun
