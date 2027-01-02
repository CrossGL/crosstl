"""Exercise both masked texture indices and check the real descriptor range against DXC."""

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conformance import directx_resources, runner, validators
from tests.conformance.process import run
from tools.coverage import execution, hlsl_texture_table, probes
from tools.coverage import runner as coverage
from tools.coverage.model import Result

WARP = "d3d12-warp"
ARRAY = hlsl_texture_table.ARRAY


def _sample(monkeypatch, direction="output", fault=None, launch=None):
    source = probes.build(ARRAY, "hlsl").source
    target = source.replace("main(", "CSMain(")
    if direction == "output":
        target = target.replace("t4)", "t2)")
    row = Result(ARRAY, direction, "supported", sources=(source, target))
    monkeypatch.delenv("CROSSTL_COVERAGE_EXECUTIONS", raising=False)
    monkeypatch.setattr(runner, "provision", lambda _: SimpleNamespace(available=True))

    def validate(path, *args, **kwargs):
        slot = 2 if "register(t2)" in path.read_text() else 4
        return [], {"boundedTextureSlot": None if fault == "unverified" else slot}

    seen = []

    def dispatch(_device, jobs, _root):
        records = []
        for index, path in enumerate(jobs):
            job = json.loads(path.read_text())
            directory = Path(job["directory"])
            inputs = directory / "input.bin"
            coordinates = np.fromfile(inputs, "<f4")[:64]
            k = int(coordinates[0]) & 1
            textures, _ = directx_resources.views(job["extras"], 2)
            seen.append((job["extras"][1]["register"], k))
            mutate = launch == index or launch == "all"
            if mutate and fault == "reversed":
                k = 1 - k
            image = np.frombuffer(textures[k], "<f4")[:64].reshape(4, 4, 4)
            columns = np.floor((coordinates % 1) * 4).astype(int)
            assert set(columns) == set(range(4))
            output = directory / "output.bin"
            words = np.fromfile(output, "<u4")
            words[:64] = image[2, columns, 0].view(np.uint32)
            record = {"status": "executed", "runtime": WARP, "device": "fixture"}
            if mutate:
                if fault == "bit":
                    words[63] ^= 1
                elif fault == "guard":
                    words[-1] ^= 1
                elif fault == "short":
                    words = words[:-1]
                elif fault == "input":
                    inputs.write_bytes(bytes(inputs.stat().st_size))
                elif fault == "device":
                    record["device"] = "other"
            words.tofile(output)
            records.append(record)
        return records

    monkeypatch.setattr(runner, "validate", validate)
    monkeypatch.setattr(runner, "execute", dispatch)
    (judged,), _ = execution.run([row], WARP, workers=1)
    return judged, seen


@pytest.mark.parametrize("direction,slot", [("input", "t4"), ("output", "t2")])
def test_each_shader_reads_both_descriptors(monkeypatch, direction, slot):
    result, seen = _sample(monkeypatch, direction)
    assert seen == [("t4", 0), ("t4", 1), (slot, 0), (slot, 1)], result
    assert result.runtime == WARP and result.outcome == "supported"
    assert not hlsl_texture_table.accepts(result, "vulkan-lavapipe")
    assert not hlsl_texture_table.accepts(
        replace(result, direction="pair", into="wgsl"), WARP
    )


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize(
    "fault", ["bit", "reversed", "guard", "input", "short", "device"]
)
def test_four_complete_readbacks_are_required(monkeypatch, index, fault):
    result, seen = _sample(monkeypatch, fault=fault, launch=index)
    assert len(seen) == 4
    if index < 2 or fault == "device":
        assert result.unrun and not result.runtime
    else:
        assert result.runtime == WARP and result.outcome == "wrong"


def test_neither_shared_errors_nor_unverified_indices_count(monkeypatch):
    shared, _ = _sample(monkeypatch, fault="reversed", launch="all")
    assert shared.unrun and not shared.runtime
    unknown, seen = _sample(monkeypatch, fault="unverified")
    assert not seen and unknown.unrun and not unknown.runtime


@pytest.mark.skipif(not validators.tool("dxc").available, reason="requires DXC")
def test_dxc_checks_unbounded_indices_and_two_slot_root_signature(tmp_path):
    dxc = validators.tool("dxc").command
    source, shader = tmp_path / "input.hlsl", tmp_path / "shader.dxil"
    declaration, signature = tmp_path / "root.hlsl", tmp_path / "root.bin"

    def compile_shader(text, entry):
        source.write_text(text)
        commands, reflection = validators.validate(source, "hlsl", shader, entry)
        assert all(cmd.status == "accepted" for cmd in commands), commands
        return reflection.get("boundedTextureSlot")

    for generate in (coverage.run_input, coverage.run_output):
        row = generate(ARRAY, "hlsl")
        assert row.outcome == "supported" and len(row.sources) == 2, row
        for i, text in enumerate(row.sources):
            entry = "CSMain" if i else "main"
            slot = 2 if i and row.direction == "output" else 4
            assert compile_shader(text, entry) == slot
            declaration.write_text(
                '#define Root "DescriptorTable(UAV(u0)), DescriptorTable(UAV(u1)), '
                f"DescriptorTable(SRV(t{slot}, numDescriptors=2)), "
                'StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT)"\n'
            )
            built = run(
                [*dxc, declaration, "-T", "rootsig_1_0", "-E", "Root", "-Fo", signature]
            )
            assert built.status == "accepted", built.log
            checked = run([*dxc, "-dumpbin", shader, "-verifyrootsignature", signature])
            assert checked.status == "accepted", checked.log
            assert compile_shader(text.replace("tex[k]", "tex[1 - k]"), entry) == slot
    original = probes.build(ARRAY, "hlsl").source
    for changed in (
        original.replace("tex[k]", "tex[k + 1]"),
        original.replace("tex[k]", "tex[3]"),
        original.replace("fin[0]", "fin[i]"),
        original.replace("& 1u", "& 3u"),
        original.replace("tex[]", "tex[2]"),
    ):
        assert compile_shader(changed, "main") is None


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="requires native runtime",
)
def test_two_descriptor_tables_on_warp():
    provided = runner.provision(WARP)
    if not provided.available:
        pytest.skip(provided.reason)
    cases = []
    for generate in (coverage.run_input, coverage.run_output):
        row = generate(ARRAY, "hlsl")
        source, target = row.sources
        cases.extend(
            [
                row,
                replace(row, sources=(source, target.replace("tex[k]", "tex[1 - k]"))),
            ]
        )
    results, used = execution.run(cases, WARP, workers=1)
    assert used == [WARP] and len(results) == 4
    for i, result in enumerate(results):
        expected = "wrong" if i % 2 else "supported"
        assert (result.runtime, result.outcome) == (WARP, expected), result
