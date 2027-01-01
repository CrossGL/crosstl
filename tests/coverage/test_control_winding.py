"""Read triangle order, spacing and points from the original Vulkan control stage."""

import os
import re
import struct
from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import runtimes, vulkan_draw, vulkan_patches
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    pairs,
    probes,
    runner,
    spirv_input,
    validators,
    vulkan_control,
    vulkan_draws,
)
from tools.coverage.model import PAIR, Result
from tools.coverage.vulkan_vertices import IndirectOutput

from .construct_grammar import construct_feature

CCW = vulkan_control.CCW
LANGUAGES = ("hlsl", "slang", "rust", "spirv")
NATIVE = pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)


@pytest.mark.parametrize("name", vulkan_control.MODES)
@pytest.mark.parametrize("language", LANGUAGES)
def test_three_point_profiles_are_directional(language, name):
    feature = construct_feature(language, name)
    assert feature.group == f"ExecutionMode.{vulkan_control.MODES[name][0]}"
    row = Result(feature, "input", "supported", sources=("native", "generated"))
    assert execution.executable(row)
    assert execution.executable(replace(row, direction="output"))
    for change in (
        dict(stage="tessellation-evaluation"),
        dict(group="ExecutionMode.SpacingEqual"),
        dict(language="glsl", target=""),
        dict(target="hlsl"),
        dict(category="stage"),
    ):
        assert not vulkan_draws.supports(replace(feature, **change))
    for other in LANGUAGES:
        target = construct_feature(other, name).target
        pair = replace(row, direction=PAIR, into=other, partner_target=target)
        assert vulkan_control.input_points(pair) == 3
        valid = (language in ("hlsl", "slang") and language != other) or (
            {language, other} == {"rust", "spirv"}
        )
        assert vulkan_draws.accepts(pair) is valid
        assert not vulkan_draws.accepts(replace(pair, partner_target="hlsl"))
        assert not vulkan_draws.accepts(replace(pair, reference="glsl"))


@pytest.mark.parametrize("name", vulkan_control.MODES)
def test_spirv_helper_must_index_only_the_three_supplied_points(tmp_path, name):
    if not validators.available("spirv") or not validators.command("spirv-dis"):
        pytest.skip("requires SPIR-V tools")
    source = probes.build(construct_feature("spirv", name), "crossgl").source
    program = runner.translate(source, ".cgl", "vulkan", "cgl")
    folder = tmp_path / "helper"
    module, problem = vulkan_draws._module(
        folder, "spirv", program, name, 0, "", origin="crossgl"
    )
    assert module, problem
    text = (folder / "checked.spvasm").read_text()

    def check(assembly):
        return vulkan_control.entry(assembly, name, "spirv", origin="crossgl")

    assert check(text) == "main"
    for mode in vulkan_control.MODES[name]:
        line = re.search(rf"^ *OpExecutionMode %\w+ {mode}\n", text, re.M)[0]
        wrong = {
            "PointMode": "VertexOrderCw",
            "VertexOrderCcw": "VertexOrderCw",
            "VertexOrderCw": "VertexOrderCcw",
            "SpacingEqual": "SpacingFractionalEven",
            "SpacingFractionalEven": "SpacingFractionalOdd",
            "SpacingFractionalOdd": "SpacingEqual",
        }[mode]
        for changed in ("", line + line, line.replace(mode, wrong)):
            with pytest.raises(InterfaceChanged):
                check(text.replace(line, changed))

    # The generated input has room for 32 points, only three are provided.
    array = re.search(r"(%\w+) = OpTypePointer Input (%\w+)\n", text)
    points = re.search(rf"(%\w+) = OpVariable {array[1]} Input\n", text)[1]
    access = re.search(rf"^ *%\w+ = OpAccessChain %\w+ {points} %\w+$", text, re.M)[0]
    fourth = re.search(r"(%\w+) = OpConstant %\w+ 3$", text, re.M)[1]
    for unsafe in (
        access.rsplit(" ", 1)[0] + " " + fourth,
        f"%all = OpLoad {array[2]} {points}\n" + access,
    ):
        assert unsafe != access
        with pytest.raises(IndirectOutput):
            check(text.replace(access, unsafe))


def test_control_stage_alone_selects_point_or_fractional_spacing():
    assert "PointMode" not in vulkan_patches.POINT_OBSERVER
    for observer in (vulkan_patches.SPACING_OBSERVER, vulkan_patches.POINT_OBSERVER):
        assert "Spacing" not in observer
    assert "VertexOrder" not in vulkan_patches.SPACING_OBSERVER
    with pytest.raises(ValueError):
        vulkan_patches.reader(0, fractional=True, control=True, first_patch=1)


@pytest.mark.parametrize(
    "name,first",
    [
        (vulkan_control.POINTS, 0),
        (vulkan_control.ODD, 0),
        (vulkan_control.EVEN, 0),
        (vulkan_control.EVEN, 2),
    ],
)
def test_patch_indices_order_and_every_word_are_checked(tmp_path, name, first):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    label = ("visible-" if first else "") + "00001-native"
    record = dict(runtime=runtime.id, status="executed", device=runtime.expect)

    def observe(image):
        (tmp_path / "pixels.bin").write_bytes(image.tobytes())
        return vulkan_draws._readback(
            tmp_path / "job", record, label, {}, name, runtime
        )["outcome"]

    image = vulkan_draws.expected(name, first_patch=first)
    assert len(image) == 64 and observe(image) == "preserved"
    if name == vulkan_control.EVEN:
        patches = image.view("<f4").reshape(2, 8, 4)
        for index, patch in enumerate(patches, first):
            assert list(patch[:6, 3]) == [index] * 6
            assert list(patch[0]) == [0, 3, 6, index]
        assert observe(vulkan_draws.expected(name, first_patch=2 - first)) == "diverged"
        rotated = image.reshape(16, 4).copy()
        rotated[0, :3] = np.roll(rotated[0, :3], 1)
        assert observe(rotated) == "unavailable"
        rotated[0, :3] = rotated[0, [0, 2, 1]]
        assert observe(rotated) == "diverged"
    else:
        patch = image.reshape(4, 4, 4)
        points = name == vulkan_control.POINTS
        assert list(patch.view("<f4")[0, :3, 0]) == ([2, 4, 6] if points else [4, 6, 2])
        assert observe(patch[:, [1, 2, 0, 3]]) == (
            "diverged" if points else "unavailable"
        )
    for index in range(64):
        changed = image.copy()
        changed[index] ^= np.uint32(1)
        assert observe(changed) == "diverged"


def _runtime(*languages):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not validators.available("spirv") or not all(
        lowering.can_lower(lang) for lang in ("glsl", *languages)
    ):
        pytest.skip("requires the hull compilers, glslang and SPIR-V tools")
    return runtime, device


@NATIVE
def test_only_control_order_changes_the_observed_corners(tmp_path):
    runtime, device = _runtime("hlsl")

    def fixture(name, source):
        binary, problem = vulkan_draws._fixture(tmp_path / name, source)
        assert binary, problem
        return binary

    assert "VertexOrder" not in vulkan_patches.WINDING_OBSERVER
    vertex = fixture("input.vert", vulkan_patches.VERTEX)
    observer = fixture("observe.spvasm", vulkan_patches.WINDING_OBSERVER)
    reader = fixture("read.geom", vulkan_patches.reader(0))
    fragment = fixture("capture.frag", vulkan_draw.CAPTURE_FRAGMENT)
    jobs = []
    modules = []
    for name in (CCW, "tessellation-control"):
        native = probes.build(construct_feature("hlsl", name), "hlsl").source
        folder = tmp_path / name
        control, problem = vulkan_draws._module(
            folder, "hlsl", native, name, 0, "", origin="hlsl"
        )
        assert control, problem
        modules.append((folder / "checked.spvasm").read_text())
        jobs.append(
            vulkan_draw.stage(
                folder / "draw",
                runtime,
                vertex,
                fragment,
                control.symbol,
                1,
                route="control",
                evaluation=(control.binary, observer, reader),
            )
        )
    assert modules[0] != modules[1]
    assert modules[0].replace("VertexOrderCcw", "VertexOrderCw") == modules[1]
    records = runtimes.execute(device, jobs, tmp_path)
    assert len(records) == 2
    frames = []
    for clockwise, job, record in zip((False, True), jobs, records):
        assert (
            record["status"] == "executed" and runtime.expect in record["device"]
        ), record
        pixels = struct.unpack("<64f", (job.parent / "pixels.bin").read_bytes())
        assert list(pixels) == vulkan_patches.control_expected(
            patch_vertices=False, clockwise=clockwise
        )
        frames.append(pixels)
    assert sum(a != b for a, b in zip(*frames)) == 32


@NATIVE
@pytest.mark.parametrize(
    "name,before,after",
    [
        (CCW, "triangle_ccw", "triangle_cw"),
        (vulkan_control.POINTS, '"point"', '"triangle_cw"'),
        (vulkan_control.ODD, "fractional_odd", "integer"),
        (vulkan_control.EVEN, "fractional_even", "fractional_odd"),
    ],
)
def test_bad_control_modes_and_patch_values_cannot_pass(name, before, after):
    runtime, _ = _runtime("hlsl", "slang")
    pair = pairs.run_pair(
        construct_feature("hlsl", name),
        "hlsl",
        "slang",
        construct_feature("slang", name),
    )
    assert pair.outcome == "supported" and pair.sources
    native, translated = pair.sources
    incorrect = translated.replace(before, after)
    collapsed = translated.replace("patch[id].position", "patch[0].position")
    level = "edges[2] = 1.0;"
    half = "edges[2] = 0.5;"
    changed = translated.replace(level, half)
    wrong = native.replace(level, half)
    assert len({translated, incorrect, collapsed, changed}) == 4 and wrong != native
    controls = [
        (native, incorrect),
        (native, collapsed),
        (native, changed),
        (wrong, changed),
    ]
    checked, devices = execution.run(
        [pair, *(replace(pair, sources=s) for s in controls)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    good, mode, points, levels, both = checked
    assert good.runtime == runtime.id and good.outcome == "supported"
    assert (
        mode.outcome == "wrong" and execution.failure(mode.detail) == execution.REBOUND
    )
    for damaged in (points, levels):
        assert (
            damaged.outcome == "wrong"
            and execution.failure(damaged.detail) == execution.DIVERGED
        )
    assert not both.runtime and "native probe diverged" in both.unrun


@NATIVE
def test_bad_last_control_point_blocks_the_even_reference(monkeypatch):
    runtime, _ = _runtime("hlsl")
    row = runner.run_input(construct_feature("hlsl", vulkan_control.EVEN), "hlsl")
    assert row.outcome == "supported" and row.sources
    # Only the fourth patch changes. The first reader still sees two
    # correct fans, so its frame alone cannot expose this failure.
    vertex = vulkan_patches.EVEN_CONTROL_VERTEX
    altered = vertex.replace(
        "    gl_Position =",
        "    if (gl_VertexIndex == 11) supplied.z *= 2.0;\n    gl_Position =",
    )
    assert altered != vertex
    monkeypatch.setattr(vulkan_patches, "EVEN_CONTROL_VERTEX", altered)
    checked, devices = execution.run([row], runtime.id, workers=1)
    assert devices == [runtime.id]
    assert not checked[0].runtime and "native probe diverged" in checked[0].unrun


def _imported(target):
    if not lowering.can_lower("hlsl") or not validators.available("spirv"):
        pytest.skip("requires DXC and SPIR-V tools")
    native = construct_feature("spirv", CCW)
    if target == "rust":
        if not validators.available("rust"):
            pytest.skip("requires rust-gpu")
        row = pairs.run_pair(native, "spirv", "rust", construct_feature("rust", CCW))
    else:
        row = runner.run_input(native, "spirv")
    assert row.outcome == "supported" and row.sources and not row.reference
    assert row.sources[0] == spirv_input.build(native).source
    return row


@pytest.mark.parametrize("target", ("spirv", "rust"))
def test_wrapped_control_points_are_initialized_once_and_accessed_in_bounds(
    target, tmp_path
):
    row = _imported(target)
    module, problem = vulkan_draws._module(
        tmp_path / "wrapped",
        target,
        row.sources[1],
        CCW,
        0,
        row.rust_profile,
        origin="spirv-import",
    )
    assert module, problem
    text = (tmp_path / "wrapped" / "checked.spvasm").read_text()

    def check(code):
        return vulkan_control.entry(code, CCW, target, origin="spirv-import")

    assert check(text) == module.symbol
    three = re.search(r"(%\w+) = OpConstant %\w+ 3$", text, re.M)[1]
    owner = re.search(r"OpIEqual %\w+ (%\w+) %\w+", text)
    every = owner[0].rsplit(" ", 1)[0] + " " + owner[1]
    changes = [(owner[0], every)]
    if target == "spirv":
        call = re.search(r"OpFunctionCall %\w+ %\w+ (%\w+) (%\w+)", text)
        initial = re.search(rf"^ *OpStore {call[1]} %\w+$", text, re.M)[0]
        function = text.split("OpFunctionParameter", 2)[-1].split("OpFunctionEnd")[0]
        copy = re.search(r"^ *OpStore %\w+ %\w+$", function, re.M)[0]
        changes.extend(
            [
                (call[0], call[0].removesuffix(call[2]) + three),
                (copy, ""),
                (copy, copy + "\n" + copy),
            ]
        )
    else:
        access = re.search(
            r"OpInBoundsAccessChain %\w+ (%\w+) (%\w+) (%\w+) (%\w+)", text
        )
        initial = re.search(rf"^ *OpStore {access[1]} %\w+$", text, re.M)[0]
        four = re.search(r"(%\w+) = OpConstant %\w+ 4$", text, re.M)[1]
        for index, bad in ((2, three), (3, three), (4, four)):
            start, end = access.span(index)
            changes.append(
                (
                    access[0],
                    text[access.start() : start] + bad + text[end : access.end()],
                )
            )
    for before, after in (*changes, (initial, ""), (initial, initial + "\n" + initial)):
        assert before != after
        with pytest.raises(IndirectOutput):
            check(text.replace(before, after))


def _wrong_scale(assembly):
    scalar = re.search(r"(%\w+) = OpTypeFloat 32", assembly)[1]
    changed, count = re.subn(
        rf"OpConstant {scalar} 2(?:\.0)?$",
        f"OpConstant {scalar} 3",
        assembly,
        flags=re.M,
    )
    assert count == 1
    return changed


@NATIVE
@pytest.mark.parametrize("target", ("spirv", "rust"))
def test_imported_control_data_and_barrier_reach_the_reader(target):
    runtime, _ = _runtime("hlsl")
    row = _imported(target)
    native, translated = row.sources
    if target == "rust":
        changed = translated.replace(" * 2.0", " * 3.0")
        missing = re.sub(
            r"^ *spirv_std::arch::control_barrier.*$", "", translated, flags=re.M
        )
    else:
        changed = _wrong_scale(translated)
        missing = re.sub(r"^ *OpControlBarrier .*?$", "", translated, flags=re.M)
    damaged = _wrong_scale(native)
    assert len({translated, changed, missing}) == 3
    controls = ((native, changed), (damaged, changed), (native, missing))
    checked, devices = execution.run(
        [row, *(replace(row, sources=s) for s in controls)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    good, wrong, both, held = checked
    assert good.runtime == runtime.id and good.outcome == "supported"
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert not both.runtime and "native probe diverged" in both.unrun
    assert not held.runtime and "single-owner" in held.unrun
