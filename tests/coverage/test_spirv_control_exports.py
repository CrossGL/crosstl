"""An imported SPIR-V hull keeps its original point helper and copies only three inputs."""

import os
import re
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import (
    execution,
    lowering,
    pairs,
    spirv_input,
    validators,
    vulkan_control,
    vulkan_draws,
)
from tools.coverage.vulkan_vertices import IndirectOutput

from .construct_grammar import construct_feature


def _pair(target, name):
    if not validators.available("spirv") or not all(
        lowering.can_lower(lang) for lang in ("hlsl", target)
    ):
        pytest.skip("requires the hull compilers and SPIR-V tools")
    feature = construct_feature("spirv", name)
    row = pairs.run_pair(feature, "spirv", target, construct_feature(target, name))
    assert row.outcome == "supported" and row.sources and not row.reference
    assert row.sources[0] == spirv_input.build(feature).source
    return row


@pytest.mark.parametrize("target", ("hlsl", "slang"))
def test_imported_point_constructors_and_helper_are_checked(tmp_path, target):
    name = vulkan_control.POINTS
    row = _pair(target, name)
    module, problem = vulkan_draws._module(
        tmp_path / "export", target, row.sources[1], name, 0, "", origin="spirv-import"
    )
    assert module, problem
    text = (tmp_path / "export" / "checked.spvasm").read_text()

    def check(code):
        return vulkan_control.entry(code, name, target, origin="spirv-import")

    assert check(text) == module.symbol
    with pytest.raises(IndirectOutput):
        vulkan_control.entry(text, name, target, origin="rust")

    # Both compilers call the single-field constructor three times and pass
    # the rebuilt patch to the original point helper.
    calls = list(
        re.finditer(r"^ *%\w+ = OpFunctionCall (%\w+) (%\w+) (%\w+)$", text, re.M)
    )
    copies = [call for call in calls if sum(c[2] == call[2] for c in calls) == 3]
    assert len(copies) == 3
    first = copies[0]
    body = text.split(f"{first[2]} = OpFunction ", 1)[1].split("OpFunctionEnd", 1)[0]
    store = re.search(r"^ *OpStore %\w+ %\w+$", body, re.M)[0]
    load = re.search(rf"^ *%\w+ = OpLoad {first[1]} %\w+$", body, re.M)[0]
    call = re.search(rf"OpFunctionCall {first[1]} (%\w+) %\w+ %\w+$", text, re.M)
    point = text.split(f"{call[1]} = OpFunction ", 1)[1].split("OpFunctionEnd", 1)[0]
    patch = re.search(r"(%\w+) = OpFunctionParameter ", point)[1]
    access = re.search(rf"OpAccessChain %\w+ {patch} (%\w+)", point)
    three = re.search(r"(%\w+) = OpConstant %\w+ 3$", text, re.M)[1]
    barrier = re.search(r"^ *OpControlBarrier .+$", text, re.M)[0]
    for before, after in (
        (store, ""),
        (store, store + "\n" + store),
        (load, ""),
        (first[0], ""),
        (copies[-1][0], copies[-1][0] + "\n" + copies[-1][0]),
        (call[0], call[0].replace(call[1], first[2])),
        (access[0], access[0].rsplit(" ", 1)[0] + " " + three),
        (barrier, ""),
        (barrier, barrier + "\n" + barrier),
    ):
        assert before != after and text.count(before) == 1
        with pytest.raises(IndirectOutput):
            check(text.replace(before, after))


@pytest.mark.skipif(
    os.getenv("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "target,name", [("hlsl", vulkan_control.CCW), ("slang", vulkan_control.ODD)]
)
def test_original_point_helper_and_raw_levels_must_match(target, name):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl"):
        pytest.skip("requires glslang")
    row = _pair(target, name)
    native, shader = row.sources
    moved = shader.replace("TEXCOORD0", "TEXCOORD1", 1)
    half = shader.replace("tessLevelInner[0] = 1.0", "tessLevelInner[0] = 0.5")
    scale = shader.replace("* 2.0", "* 3.0")
    scale_id = re.search(r"OpVectorTimesScalar %\w+ %\w+ (%\w+)", native)[1]
    scale_value = re.search(rf"{scale_id} = OpConstant %\w+ 2$", native, re.M)[0]
    wrong = native.replace(scale_value, scale_value[:-1] + "3")
    assert len({shader, moved, half, scale}) == 4 and native != wrong
    cases = ((native, moved), (native, half), (native, scale), (wrong, scale))
    checked, devices = execution.run(
        [row, *(replace(row, sources=s) for s in cases)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    original, changed, levels, points, both = checked
    assert original.runtime == runtime.id and original.outcome == "supported"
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
