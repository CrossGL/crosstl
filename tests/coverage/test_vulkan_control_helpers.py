"""The CrossGL hull templates supply patch constants through a shared helper."""

import os
import re
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    probes,
    runner,
    validators,
    vulkan_control,
    vulkan_draws,
)
from tools.coverage.vulkan_vertices import IndirectOutput

from .construct_grammar import construct_feature

CONTROL = "tessellation-control"


@pytest.mark.parametrize("name", [CONTROL, vulkan_control.EXTRA])
@pytest.mark.parametrize("language", ["glsl", "spirv"])
def test_hull_outputs_match_the_template_and_use_the_caller_patch(
    tmp_path, name, language
):
    feature = construct_feature(language, name)
    source = probes.build(feature, "crossgl").source
    assert "@outputtopology(triangle_cw)" in source
    assert "@partitioning(integer)" in source
    target = "opengl" if language == "glsl" else "vulkan"
    program = runner.translate(source, ".cgl", target, "cgl")
    if (
        not validators.available("spirv")
        or not validators.command("spirv-dis")
        or (language == "glsl" and not lowering.can_lower(language))
    ):
        pytest.skip("requires GLSL and SPIR-V validators")
    folder = tmp_path / "hull"
    module, problem = vulkan_draws._module(
        folder, language, program, name, 0, "", origin="crossgl"
    )
    assert module, problem
    assembly = (folder / "checked.spvasm").read_text()
    assert vulkan_control.entry(assembly, name, language, hull=True) == "main"
    if language == "spirv":
        for mode in ("VertexOrderCcw", "SpacingFractionalOdd"):
            before = "VertexOrderCw" if mode == "VertexOrderCcw" else "SpacingEqual"
            with pytest.raises(InterfaceChanged):
                vulkan_control.entry(
                    assembly.replace(before, mode), name, language, hull=True
                )

    barrier = re.search(r"^ *OpControlBarrier .*\n", assembly, re.M)[0]
    without = assembly.replace(barrier, "")
    owner = re.search(r"OpIEqual %\w+ (%\w+) (%\w+)", assembly)
    label = re.search(r"OpBranchConditional %\w+ (%\w+) ", assembly)[1]
    # Move the barrier to the branch taken only by invocation zero. This
    # must be refused by reflection, never submitted to a driver.
    branch = label + " = OpLabel\n"
    point = re.search(r"^ *OpStore .*\n(?= *OpControlBarrier)", assembly, re.M)[0]
    scalar = re.search(r"(%\w+) = OpTypeFloat 32", assembly)[1]
    level = re.search(rf"(%\w+) = OpConstant {scalar} 1$", assembly, re.M)
    first = re.search(rf"^ *OpStore %\w+ {level[1]}$", assembly, re.M)[0]
    for unsafe in (
        without,
        without.replace(branch, branch + barrier),
        assembly.replace(owner[0], owner[0].removesuffix(owner[2]) + owner[1]),
        assembly.replace(point, point + point),
        assembly.replace(first, ""),
        assembly.replace(level[0], level[0][:-1] + "2"),
    ):
        assert unsafe != assembly
        with pytest.raises(IndirectOutput):
            vulkan_control.entry(unsafe, name, language, hull=True)
    half = assembly.replace(level[0], level[0][:-1] + "0.5")
    assert vulkan_control.entry(half, name, language, hull=True) == "main"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize("name", [CONTROL, vulkan_control.EXTRA])
def test_hull_outputs_require_the_original_and_every_patch_word(name):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires GLSL and SPIR-V validators")
    row = runner.run_output(construct_feature("glsl", name), "glsl")
    assert row.outcome == "supported" and row.sources
    source, target = row.sources
    source_bad = source.replace("Outer[0] = 1.0", "Outer[0] = 0.5")
    wrong = target.replace("edges[0] = 1.0", "edges[0] = 0.5")
    if name == vulkan_control.EXTRA:
        source_bad = source.replace("extra = position[0]", "extra = position[1]")
        wrong = target.replace("extra = tc_in_position[0]", "extra = tc_in_position[1]")
    missing = target.replace("barrier();", "")
    outside = target.replace("tc_in_position[id]", "tc_in_position[3]")
    assert source_bad != source and len({target, wrong, missing, outside}) == 4
    changed = [
        (source, wrong),
        (source_bad, wrong),
        (source, missing),
        (source, outside),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=pair) for pair in changed)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    good, damaged, both, *unsafe = checked
    assert good.runtime == runtime.id and good.outcome == "supported"
    assert (
        damaged.outcome == "wrong"
        and execution.failure(damaged.detail) == execution.DIVERGED
    )
    assert not both.runtime and "native probe diverged" in both.unrun
    assert all(not r.runtime and "single-owner" in r.unrun for r in unsafe)


def test_optimized_hull_must_cross_the_barrier_once_after_each_position(tmp_path):
    name = CONTROL
    feature = construct_feature("rust", name)
    if (
        not validators.available("rust")
        or not validators.command("spirv-dis")
        or not validators.command("spirv-val")
    ):
        pytest.skip("requires rust-gpu and SPIR-V tools")
    program = runner.translate(
        probes.build(feature, "crossgl").source, ".cgl", "rust", "cgl"
    )
    folder = tmp_path / "rust"
    module, problem = vulkan_draws._module(
        folder, "rust", program, name, 0, feature.target, origin="crossgl"
    )
    assert module, problem
    assembly = (folder / "checked.spvasm").read_text()
    assert vulkan_control.entry(assembly, name, "rust", hull=True)
    barrier = re.search(r"^ *OpControlBarrier .*\n", assembly, re.M)[0]
    position = re.search(r"^ *OpStore .*\n(?= *OpControlBarrier)", assembly, re.M)[0]
    owner = re.search(
        r"OpIEqual .*\n *OpSelectionMerge .*\n *OpBranchConditional %\w+ (%\w+)",
        assembly,
    )
    label = owner[1] + " = OpLabel\n"
    # A branch that reconverges just before the barrier still needs one
    # common path. Unlike rust-gpu's bounds checks, this one depends
    # on the identity of the invocation.
    condition = re.search(r"OpIEqual .*", assembly)[0]
    split = (
        f"%shortcut = {condition}\n"
        "OpSelectionMerge %finish None\n"
        "OpBranchConditional %shortcut %finish %side\n"
        "%side = OpLabel\n"
        "OpBranch %finish\n"
        "%finish = OpLabel\n"
    )
    no_barrier = assembly.replace(barrier, "")
    for unsafe in (
        no_barrier,
        assembly.replace(barrier, split + barrier),
        assembly.replace(barrier, barrier + barrier),
        no_barrier.replace(position, barrier + position),
        no_barrier.replace(label, label + barrier),
        assembly.replace(
            barrier, barrier.replace(barrier.split()[1], barrier.split()[2])
        ),
    ):
        assert unsafe != assembly
        with pytest.raises(IndirectOutput):
            vulkan_control.entry(unsafe, name, "rust", hull=True)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_optimized_hull_compares_a_three_point_patch_before_and_after_translation():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if (
        not validators.available("rust")
        or not validators.command("spirv-val")
        or not validators.command("spirv-dis")
        or not lowering.can_lower("glsl")
    ):
        pytest.skip("requires rust-gpu, glslang and SPIR-V validators")
    row = runner.run_output(construct_feature("rust", CONTROL), "rust")
    assert row.outcome == "supported" and row.sources
    source, target = row.sources
    source_bad = source.replace("outer[2] = 1.0;", "outer[2] = 0.5;")
    wrong = target.replace("edges[2] = 1.0;", "edges[2] = 0.5;")
    # Before the typed width fix this module copied a whole 32-element array.
    old = target.replace("tc_in_position: [Vec4; 3]", "tc_in_position: [Vec4; 32]")
    assert source != source_bad and len({target, wrong, old}) == 3
    cases = [
        row,
        replace(row, sources=(source, wrong)),
        replace(row, sources=(source_bad, wrong)),
        replace(row, sources=(source, old)),
    ]
    checked, devices = execution.run(cases, runtime.id, workers=1)
    assert devices == [runtime.id]
    good, damaged, both, unsafe = checked
    assert good.runtime == runtime.id and good.outcome == "supported"
    assert (
        damaged.outcome == "wrong"
        and execution.failure(damaged.detail) == execution.DIVERGED
    )
    assert not both.runtime and "native probe diverged" in both.unrun
    assert not unsafe.runtime and "single-owner" in unsafe.unrun


def test_typed_hull_requires_the_control_profile_for_the_rust_output():
    from tools.coverage import rustgpu
    from tools.coverage.model import Result

    feature = construct_feature("rust", CONTROL)
    row = Result(feature, "output", "supported", sources=("native", "generated"))
    assert vulkan_draws.accepts(row) and vulkan_control.input_points(row) == 3
    for other in (
        replace(feature, name=vulkan_control.EXTRA, category="graphics"),
        replace(feature, target=""),
        replace(feature, target=rustgpu.EVALUATION_CORE),
    ):
        assert not vulkan_draws.accepts(replace(row, feature=other))
