"""Only the WARP Load probes may inspect multisample texels, after a per-sample draw."""

import json
import os
import re
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conformance import runner, validators
from tools.coverage import execution, hlsl_multisample, probes
from tools.coverage import runner as coverage
from tools.coverage.model import Result

WARP = "d3d12-warp"
CASES = hlsl_multisample.QUERIES + hlsl_multisample.LOADS


def _row(feature, direction):
    source = probes.build(feature, "hlsl").source
    target = source.replace("main(", "CSMain(")
    if direction == "output":
        target = target.replace("register(t4)", "register(t2)")
    return Result(feature, direction, "supported", sources=(source, target))


def _run(monkeypatch, row, fault=None, role=1):
    monkeypatch.delenv("CROSSTL_COVERAGE_EXECUTIONS", raising=False)
    monkeypatch.setattr(runner, "provision", lambda _: SimpleNamespace(available=True))
    array = row.feature.group == "Texture2DArrayMS"
    texture = "Texture2DMSArray" if array else "Texture2DMS"
    registers = ["t4", "t2" if row.direction == "output" else "t4"]
    launches = []

    def validate(path, *args, **kwargs):
        index = int("CSMain(" in path.read_text())
        binding = texture, row.feature.spelling, registers[index]
        if fault == "reflection" and index == role:
            return [], {}
        return [], {"sampleQuery": binding}

    def dispatch(_device, jobs, _root):
        results = []
        for path in jobs:
            job = json.loads(path.read_text())
            directory = Path(job["directory"])
            index = int("CSMain(" in Path(job["artifact"]).read_text())
            launches.append(index)
            (srv,) = job["extras"]
            assert srv["register"] == registers[index]
            uploaded = directory / "input.bin"
            if row.feature.spelling == "Load":
                assert srv["kind"] == "sample-load"
                assert srv["extent"] == [4, 4, 4 if array else 1]
                assert srv["dimension"] == (11 if array else 10)
                data = np.fromfile(uploaded, np.int32)
                coordinates = [
                    tuple(data[i : i + (4 if array else 3)]) for i in range(64)
                ]
                triples = set(product(range(4), repeat=3))
                assert {p[:3] for p in coordinates} == triples
                assert {p[-3:] for p in coordinates} == triples
                pixels = []
                for x, y, *layer, sample in coordinates:
                    if fault == "resolve" and (role == "both" or index == role):
                        sample = 0
                    pixels.extend([1 + x, 5 + y, 9 + (layer or [0])[0], 13 + sample])
                values = np.float16(pixels).astype(np.float32).view(np.uint32)
            elif row.feature.spelling == "GetDimensions":
                assert srv["extent"] == [7, 3, 2 if array else 1]
                values = np.tile(np.uint32([7, 3, 2, 4] if array else [7, 3, 4]), 64)
            else:
                assert srv["extent"] == [7, 3, 2 if array else 1]
                indices = np.fromfile(uploaded, np.int32)[:64]
                assert set(indices) == {0, 1, 2, 3}
                pattern = np.float32(
                    [[-0.125, -0.375], [0.375, -0.125], [-0.375, 0.125], [0.125, 0.375]]
                )
                values = pattern[indices].reshape(-1).view(np.uint32)
            output = directory / "output.bin"
            words = np.fromfile(output, np.uint32)
            words[: values.size] = values
            record = {"status": "executed", "runtime": WARP, "device": "fixture"}
            if index == role or role == "both":
                if fault == "bit":
                    words[values.size - 1] ^= 1
                if fault == "padding":
                    words[values.size] ^= 1
                if fault == "guard":
                    words[-1] ^= 1
                if fault == "short":
                    words = words[:-1]
                if fault == "input":
                    uploaded.write_bytes(bytes(uploaded.stat().st_size))
                if fault == "device":
                    record["device"] = "other"
                if fault == "runtime":
                    record["runtime"] = "vulkan-lavapipe"
            words.tofile(output)
            results.append(record)
        return results

    monkeypatch.setattr(runner, "validate", validate)
    monkeypatch.setattr(runner, "execute", dispatch)
    (judged,), _ = execution.run([row], WARP, workers=1)
    return judged, launches


@pytest.mark.parametrize("feature", CASES, ids=lambda f: f.name)
@pytest.mark.parametrize("direction", ["input", "output"])
def test_each_complete_readback_uses_the_declared_texture(
    monkeypatch, feature, direction
):
    row = _row(feature, direction)
    judged, launches = _run(monkeypatch, row)
    assert (
        launches == [0, 1] and judged.runtime == WARP and judged.outcome == "supported"
    )
    assert not hlsl_multisample.accepts(row, "vulkan-lavapipe")
    assert not hlsl_multisample.accepts(
        replace(row, direction="pair", into="wgsl"), WARP
    )
    assert not hlsl_multisample.accepts(
        replace(row, feature=replace(feature, signature=None)), WARP
    )
    shared, _ = _run(monkeypatch, row, "bit", "both")
    assert not shared.runtime and "its native probe" in shared.unrun


@pytest.mark.parametrize(
    "fault",
    ["bit", "padding", "guard", "short", "input", "reflection", "device", "runtime"],
)
@pytest.mark.parametrize("role", [0, 1])
@pytest.mark.parametrize(
    "feature",
    [hlsl_multisample.QUERIES[-1], hlsl_multisample.LOADS[-1]],
    ids=lambda f: f.name,
)
def test_both_views_need_independent_verified_results(
    monkeypatch, fault, role, feature
):
    result, launches = _run(monkeypatch, _row(feature, "output"), fault, role)
    assert launches == ([1 - role] if fault == "reflection" else [0, 1])
    if role == 0 or fault in {"reflection", "device", "runtime"}:
        assert not result.runtime and result.unrun
    else:
        assert result.runtime == WARP and result.outcome == "wrong"


@pytest.mark.parametrize("feature", hlsl_multisample.LOADS, ids=lambda f: f.name)
def test_fixed_sample_zero_cannot_pass_even_if_both_programs_agree(
    monkeypatch, feature
):
    row = _row(feature, "input")
    shared, _ = _run(monkeypatch, row, "resolve", "both")
    assert not shared.runtime and "its native probe" in shared.unrun
    changed, _ = _run(monkeypatch, row, "resolve", 1)
    assert (changed.runtime, changed.outcome) == (WARP, "wrong")


def _generated():
    for feature in CASES:
        for generate in (coverage.run_input, coverage.run_output):
            row = generate(feature, "hlsl")
            assert row.outcome == "supported" and len(row.sources) == 2, row
            yield row


def _fault(row):
    native, target = row.sources
    if row.feature.spelling == "GetDimensions":
        constructor = f"uint{len(row.feature.signature.params)}("
        changed = target.replace(constructor + "a0, a1,", constructor + "a1, a0,")
    elif row.feature.spelling == "Load":
        # Swap the first coordinate and sample. Both remain in bounds.
        location = (
            "int3(a1, a0.yz)"
            if row.feature.group == "Texture2DArrayMS"
            else "int2(a1, a0.y)"
        )
        changed = target.replace("Load(a0, a1)", f"Load({location}, a0.x)")
    else:
        changed = target.replace("GetSamplePosition(a0)", "GetSamplePosition(a0 ^ 1)")
    assert changed != target
    return replace(row, sources=(native, changed))


@pytest.mark.skipif(not validators.tool("dxc").available, reason="requires DXC")
def test_dxc_confirms_queries_and_refuses_a_mixed_texel_load(tmp_path):
    source, binary = tmp_path / "query.hlsl", tmp_path / "query.dxil"

    def reflect(text, entry):
        source.write_text(text)
        commands, reflection = validators.validate(source, "hlsl", binary, entry)
        assert all(cmd.status == "accepted" for cmd in commands), commands
        return reflection.get("sampleQuery")

    for row in _generated():
        for i, text in enumerate(row.sources):
            query = reflect(text, "CSMain" if i else "main")
            assert query == hlsl_multisample.binding(row, bool(i))
        original = binary.read_bytes()
        assert reflect(_fault(row).sources[1], "CSMain") == query
        assert binary.read_bytes() != original
    text = probes.build(CASES[1], "hlsl").source
    load = "r + obj.Load(int2(0, 0), a0).xy"
    assert reflect(text.replace("outp[i] = r;", f"outp[i] = {load};"), "main") is None
    for feature in hlsl_multisample.LOADS:
        text = probes.build(feature, "hlsl").source
        expected = reflect(text, "main")
        assert expected and expected[1] == "Load"
        for sample in ("a0.x", "0"):
            assert (
                reflect(text.replace("Load(a0, a1)", f"Load(a0, {sample})"), "main")
                == expected
            )
        assert reflect(text.replace("register(u0)", "register(u3)"), "main") is None
        for sample in ("a1 + 4", "iin[i + 4u]", "4", "-1"):
            assert (
                reflect(text.replace("Load(a0, a1)", f"Load(a0, {sample})"), "main")
                is None
            )


@pytest.mark.skipif(not validators.tool("dxc").available, reason="requires DXC")
def test_draw_shaders_retain_sample_frequency_and_layer(tmp_path):
    from tests.conformance.process import run
    from tests.conformance.runtimes import REPOSITORY

    worker = (REPOSITORY / "crosstl/project/directx_runtime_worker.cpp").read_text()
    shader = tmp_path / "draw.hlsl"
    shader.write_text(re.search(r'R"hlsl\((.*?)\)hlsl"', worker, re.DOTALL).group(1))
    dxc = validators.tool("dxc").command
    # The draw pushes exactly one layer at b0, visible only to the pixel shader.
    root, signature = tmp_path / "root.hlsl", tmp_path / "root.bin"
    root.write_text(
        '#define DRAW "RootConstants(num32BitConstants=1, b0, visibility=SHADER_VISIBILITY_PIXEL)"\n'
    )
    built = run([*dxc, "-T", "rootsig_1_0", "-E", "DRAW", root, "-Fo", signature])
    assert built.status == "accepted", built.log
    for entry, profile in (("vertex", "vs_6_0"), ("pixel", "ps_6_0")):
        binary = tmp_path / f"{entry}.dxil"
        built = run([*dxc, "-T", profile, "-E", entry, shader, "-WX", "-Fo", binary])
        assert built.status == "accepted" and validators.dxil_is_signed(
            binary
        ), built.log
        verified = run([*dxc, "-dumpbin", "-verifyrootsignature", signature, binary])
        assert verified.status == "accepted", verified.log
    dump = run([*dxc, "-dumpbin", binary], separate_stderr=True)
    assert dump.status == "accepted"
    assert "call i32 @dx.op.sampleIndex" in dump.log
    assert "call %dx.types.CBufRet.i32 @dx.op.cbufferLoadLegacy" in dump.log
    assert dump.log.count("call void @dx.op.storeOutput.f32") == 4


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="requires native runtime",
)
def test_multisample_queries_on_warp():
    provided = runner.provision(WARP)
    if not provided.available:
        pytest.skip(provided.reason)
    rows = list(_generated())
    faults = [_fault(row) for row in rows]
    judged, used = execution.run(rows + faults, WARP, workers=1)
    assert used == [WARP] and len(judged) == 2 * len(rows)
    for i, result in enumerate(judged):
        expected = "supported" if i < len(rows) else "wrong"
        assert (result.runtime, result.outcome) == (WARP, expected), result
