"""Complete output strips and their visible control use the same declared topology."""

import os
import struct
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
    vulkan_geometry,
    vulkan_strip_feedback,
)
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature
from .test_vulkan_geometry import _MODULE


@pytest.mark.parametrize("name", vulkan_geometry.STRIPS)
def test_complete_strip_requires_a_fresh_position_for_every_vertex(name):
    mode, count = vulkan_geometry.STRIPS[name]
    emit = "OpStore %3 %13\nOpEmitVertex\n"
    text = (
        _MODULE.replace("InputLinesAdjacency", "InputPoints")
        .replace("OutputPoints", mode)
        .replace("OutputVertices 1", f"OutputVertices {count}")
        .replace("OpConstant %6 4", "OpConstant %6 1")
        .replace(emit, emit * count)
    )

    def check(data):
        return vulkan_geometry.entry(data, name, "glsl")

    assert check(text) == "draw"
    for broken in (
        text.replace(mode, "OutputPoints"),
        text.replace(emit, "", 1),
        text.replace(emit, emit * 2, 1),
        text.replace(emit, emit + "OpEndPrimitive\n", 1),
        text.replace("OpEndPrimitive", "OpEndPrimitive\nOpEndPrimitive"),
        text.replace(emit + emit, emit + "OpEmitVertex\n"),
        text.replace("OpConstantNull", "OpUndef"),
    ):
        with pytest.raises(InterfaceChanged):
            check(broken)


@pytest.mark.parametrize("direction", ["input", "output", PAIR])
def test_the_visible_control_is_separate_from_the_original_link_pair(
    monkeypatch, direction
):
    name = "geometry-output-triangle-strip"
    feature = construct_feature("glsl", name)
    row = Result(
        feature, direction, "supported", into="hlsl" if direction == PAIR else ""
    )
    submitted = []

    def translate(source, suffix, backend, *args, **kwargs):
        assert source.count("EmitVertex();") == 3 and "0.875" in source
        assert " * 2.0" not in source
        submitted.append(backend)
        return source + "// translated"

    monkeypatch.setattr(runner, "translate", translate)
    monkeypatch.setattr(
        runner, "_validated", lambda *args: validators.Verdict(True, "")
    )
    checked = runner._with_sources(
        row, "native", "unchanged", None, validators.Verdict(True, "")
    )
    assert checked.sources == ("native", "unchanged")
    assert checked.companion_sources[1].endswith("// translated")
    assert not checked.visible_mesh
    assert (
        submitted
        == {"input": ["cgl", "opengl"], "output": ["opengl"], PAIR: ["directx"]}[
            direction
        ]
    )

    monkeypatch.setattr(
        runner, "_validated", lambda *args: validators.Verdict(False, "invalid fixture")
    )
    absent = runner._with_sources(
        row, "native", "unchanged", None, validators.Verdict(True, "")
    )
    assert not execution.executable(absent)
    assert "invalid fixture" in absent.unrun

    # A rejected translated companion is a real translation failure, even
    # though the original linked successfully.
    verdicts = iter(
        (validators.Verdict(True, ""), validators.Verdict(False, "bad projection"))
    )
    monkeypatch.setattr(runner, "_validated", lambda *args: next(verdicts))
    rejected = runner._with_sources(
        row, "native", "unchanged", None, validators.Verdict(True, "")
    )
    assert rejected.outcome == "wrong" and not rejected.runtime
    assert "bad projection" in rejected.detail


@pytest.mark.parametrize("pair", [(), ("a",), ("a", ""), ("", "b"), ("a", "b", "c")])
def test_partial_strip_pairs_cannot_schedule_a_control(pair):
    feature = construct_feature("glsl", "geometry-output-line-strip")
    row = Result(
        feature,
        "input",
        "supported",
        sources=("native", "translated"),
        companion_sources=pair,
    )
    assert list(vulkan_draws._draw_pairs([(7, row)])) == [
        ("00007", row, row.sources, False)
    ]


@pytest.mark.parametrize("name", vulkan_geometry.STRIPS)
def test_clear_and_written_pixels_have_independent_expectations(name):
    import numpy as np

    clear = (-11, -12, -13, -14)
    collapsed = vulkan_draws.expected(name).view("<f4").reshape(4, 4, 4)
    visible = vulkan_draws.expected(name, visible=True).view("<f4").reshape(4, 4, 4)
    assert np.all(collapsed == clear)
    for y in range(4):
        for x in range(4):
            depth = ((1, 2), (3, 4))[y // 2][x // 2] / 8
            covered = y % 2 == 0 or (
                name == "geometry-output-triangle-strip" and x % 2 == 0
            )
            expected = (x + 0.5, y + 0.5, depth, 1) if covered else clear
            assert tuple(visible[y, x]) == expected


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize("name", vulkan_geometry.STRIPS)
def test_neither_a_blank_strip_nor_a_bad_reference_can_pass(name):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not (lowering.can_lower("glsl") and validators.available("spirv")):
        pytest.skip("requires glslang and spirv-tools")
    row = runner.run_input(construct_feature("glsl", name), "glsl")
    assert row.sources and row.companion_sources, row.detail or row.unrun
    source, target = row.companion_sources
    broken = row.sources[1]
    if name == "geometry-output-line-strip":
        mutated = target.replace("vec4(1.0,", "vec4(0.375,")
        words = 16
    else:
        # Reverse the winding without changing the covered pixels.
        first, second = "vec4(0.875, 0.0,", "vec4(0.0, 0.875,"
        assert first in target and second in target
        mutated = (
            target.replace(first, "TEMP").replace(second, first).replace("TEMP", second)
        )
        words = 12
    assert mutated != target
    # Changing only the original scale leaves the raw attachment, visible
    # projection and all compiler/interface checks unchanged.
    raw, translated = row.sources
    assert raw.count(" * 2.0") == translated.count(" * 2.0") == 1
    rows = [
        row,
        replace(row, companion_sources=(source, broken)),
        replace(row, companion_sources=(row.sources[0], broken)),
        replace(row, sources=(row.sources[0], target)),
        replace(row, companion_sources=()),
        replace(row, companion_sources=(source, mutated)),
        replace(row, sources=(raw, translated.replace(" * 2.0", " * 4.0"))),
        replace(row, sources=(raw.replace(" * 2.0", " * 4.0"), translated)),
    ]
    good, collapsed, native, original, missing, shape, scale, reference = execution.run(
        rows, runtime.id, workers=1
    )[0]
    assert good.runtime == runtime.id and good.outcome == "supported", good.unrun
    for wrong in collapsed, original, shape, scale:
        assert wrong.runtime == runtime.id and wrong.outcome == "wrong", wrong.unrun
        assert "computes different results" in wrong.detail
    assert f"{words} output words differ" in shape.detail
    assert not native.runtime and "native probe" in native.unrun
    assert not reference.runtime and "geometry feedback position 1" in reference.unrun
    assert (
        reference.companion_sources == scale.companion_sources == row.companion_sources
    )
    assert not missing.runtime and "Missing visible strip control" in missing.unrun


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


@pytest.mark.parametrize("block", ["", "%7"])
def test_feedback_adds_only_the_five_declarations(tmp_path, monkeypatch, block):
    _feedback_declarations(tmp_path, monkeypatch, block, ())


@pytest.mark.parametrize("block", ["", "%7"])
def test_two_streams_need_three_additional_binding_declarations(
    tmp_path, monkeypatch, block
):
    _feedback_declarations(tmp_path, monkeypatch, block, ("%9",))


def _feedback_declarations(tmp_path, monkeypatch, block, extra):
    # Opaque header and body words must remain exactly as received. The
    # execution mode and annotation are the two insertion points after it.
    header = _words(0x07230203, 0x10300, 97, 25, 0)
    first = _words(0x20011, 2, 0x3000E, 0, 1)
    mode = _words(0x30010, 5, 19)
    body = _words(0x40047, 3, 11, 0, 0x100FD, 0x10038)
    original = header + first + mode + body
    path = tmp_path / "geometry.spv"
    path.write_bytes(original)
    expected = (
        header
        + _words(0x20011, 53)
        + first
        + _words(0x30010, 5, 11)
        + mode
        + (
            _words(0x40047, 9, 36, 1, 0x40047, 9, 37, 16, 0x40047, 9, 35, 0)
            if extra
            else b""
        )
        + _words(0x40047, 3, 36, 0, 0x40047, 3, 37, 16)
        + (_words(0x50048, 7, 0, 35, 0) if block else _words(0x40047, 3, 35, 0))
        + body
    )
    module = vulkan_draws._Module(
        path, "draw", True, 0, False, position=("%5", "%3", block, *extra, "vulkan1.2")
    )
    probe = vulkan_strip_feedback.capture
    monkeypatch.setattr(validators, "command", lambda name: ())
    assert probe(module)[0] is None
    monkeypatch.setattr(validators, "command", lambda name: (name,))
    assert probe(replace(module, position=()))[0] is None
    commands = []

    def validate(command, folder):
        assert folder == str(tmp_path)
        assert command[:-1] == ["spirv-val", "--target-env", "vulkan1.2"]
        assert command[-1].read_bytes() == expected
        commands.append(command)
        return validators.Verdict(len(commands) == 1, "invalid control")

    monkeypatch.setattr(validators, "run", validate)
    capture, reason = probe(module)
    assert not reason and capture.binary != path
    assert capture.binary.read_bytes() == expected and path.read_bytes() == original
    failed, reason = probe(module)
    assert failed is None and "invalid control" in reason
    for broken in (
        original[:19],
        original[:-1],
        header + _words(0),
        header + _words(0x20011),
        header + first + mode,
        header + body + mode,
    ):
        path.write_bytes(broken)
        assert probe(module)[0] is None
    assert len(commands) == 2


@pytest.mark.parametrize("side", ["native", "translated"])
@pytest.mark.parametrize("error", [None, "VK_EXT_transform_feedback unavailable"])
def test_no_credit_from_matching_frames_without_capture(side, error):
    import numpy as np

    records, outputs = {}, {}
    for name in ("native", "translated"):
        for prefix in ("", "visible-", "feedback-"):
            key = f"{prefix}00000-{name}"
            if name == side and prefix == "feedback-":
                if error:
                    records[key] = dict(outcome="unavailable", message=error)
                continue
            records[key] = dict(outcome="preserved")
            outputs[key] = np.zeros(64, dtype="<u4")
    vulkan_draws._join_control(0, records, outputs, "visible strip")
    vulkan_draws._join_control(
        0, records, outputs, "strip feedback", prefix="feedback-"
    )
    assert records[f"00000-{side}"] == dict(
        outcome="unavailable", message=error or "Missing strip feedback control"
    )
    assert outputs[f"00000-{side}"].size == 128
