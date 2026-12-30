"""DXC ignores vk::offset for DXIL. The generated DirectX fallback must still honor it."""

import json
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conformance import native, runner
from tests.conformance.interface import InterfaceChanged, interface
from tests.coverage.construct_grammar import construct_feature
from tools.coverage import execution, probes
from tools.coverage.model import Result
from tools.coverage.storage_probes import buffer_probe

PUSH = "push-constant"
OFFSET = "push-constant-offset"
WARP = "d3d12-warp"


def _row(name=OFFSET, direction="input"):
    feature = construct_feature("hlsl", name)
    source = probes.build(feature, "hlsl").source
    register = 1 if name == OFFSET else 0
    translated = (
        source[: source.index("struct Constants")]
        + (
            "cbuffer Params : register(b2) {\n"
            f"    float scale : packoffset(c{register});\n"
            f"    float bias : packoffset(c{register}.y);\n"
            "};\n"
        )
        + source[source.index("[numthreads") :].replace("pc.", "")
    )
    return Result(feature, direction, "supported", sources=(source, translated))


def _run(monkeypatch, row, fault=None, *, reflection=None):
    monkeypatch.delenv("CROSSTL_COVERAGE_EXECUTIONS", raising=False)
    monkeypatch.setattr(runner, "provision", lambda _: SimpleNamespace(available=True))

    def validate(path, *a, **k):
        if "[[vk::push_constant]]" in path.read_text():
            blocks = [("cb0", "1")]
        else:
            blocks = [("cb2", "1")]
        if reflection is not None and blocks[0][0] == reflection[0]:
            blocks = reflection[1]
        return [], {"cbvs": blocks}

    monkeypatch.setattr(runner, "validate", validate)
    launches = []

    def dispatch(_device, jobs, _root):
        for path in jobs:
            job = json.loads(path.read_text())
            directory = Path(job["directory"])
            slot = job["constants"]["slot"]
            assert job["constants"]["register"] == f"b{slot}"
            assert slot in (0, 2)
            payload, _, _ = native.d3d12_request(job, b"shader")
            assert struct.pack("<4I2Q", native.D3D12_CBV, slot, 2, 0, 0, 256) in payload
            data = (directory / native.CONSTANTS).read_bytes()
            offset = 16 if slot == 2 and row.feature.name == OFFSET else 0
            scale, bias = struct.unpack_from("<ff", data, offset)
            if row.feature.name == OFFSET:
                assert struct.unpack_from("<ff", data, 16 - offset) != (scale, bias)
            index = len(launches)
            launches.append((slot, scale, bias))
            inputs = struct.unpack("<64f", (directory / "input.bin").read_bytes())
            assert inputs == tuple((i - 32) / 8 for i in range(64))
            if fault == (index, "offset"):
                scale, bias = struct.unpack_from("<ff", data, 16 - offset)
            result = bytearray(struct.pack("<64f", *(x * scale + bias for x in inputs)))
            if fault == (index, "bit"):
                result[-4] ^= 1
            output = directory / "output.bin"
            result.extend(output.read_bytes()[256:])
            if fault == (index, "guard"):
                result[-1] ^= 1
            if fault == (index, "short"):
                result = result[:-4]
            output.write_bytes(result)
        return [{"status": "executed"} for _ in jobs]

    monkeypatch.setattr(runner, "execute", dispatch)
    [judged], _ = execution.run([row], WARP, workers=1)
    return judged, launches


@pytest.mark.parametrize(
    "name,coefficients",
    [(PUSH, ((2.5, -1.75), (3.25, 0.5))), (OFFSET, ((1.5, -0.25), (4, 0.75)))],
)
@pytest.mark.parametrize("direction", ["input", "output"])
def test_different_cbvs_and_offsets_receive_the_same_values(
    monkeypatch, name, coefficients, direction
):
    row = _row(name, direction)
    result, launches = _run(monkeypatch, row)
    assert launches == [(slot, *ab) for slot in (0, 2) for ab in coefficients], result
    assert result.runtime == WARP and result.outcome == "supported"
    assert not buffer_probe(row, via_spirv=True)
    assert not buffer_probe(
        replace(row, into="hlsl", direction="pair"), via_spirv=False
    )
    assert not buffer_probe(
        replace(row, feature=replace(row.feature, group="other")), via_spirv=False
    )


@pytest.mark.parametrize("fault", ["bit", "offset", "guard", "short"])
@pytest.mark.parametrize("index", range(4))
def test_each_word_and_guard_of_both_launches_matters(monkeypatch, index, fault):
    result, launches = _run(monkeypatch, _row(), (index, fault))
    assert len(launches) == 4
    if index < 2:
        assert result.unrun and not result.runtime and result.outcome == "supported"
    else:
        assert result.outcome == "wrong" and result.runtime == WARP


@pytest.mark.parametrize("bad", ["[[vk::offset(8)]]", "", "[[vk::offset(12)]]"])
def test_missing_or_changed_source_offsets_are_not_a_reference(monkeypatch, bad):
    row = _row()
    source, target = row.sources
    result, launches = _run(
        monkeypatch,
        replace(row, sources=(source.replace("[[vk::offset(16)]]", bad), target)),
    )
    assert not result.runtime and result.unrun
    assert not any(slot == 0 for slot, _, _ in launches)


def test_implicit_binding_is_only_for_a_single_known_push_declaration(tmp_path):
    source, _ = _row().sources
    path = tmp_path / "native.hlsl"
    path.write_text(source)
    with pytest.raises(InterfaceChanged, match="explicit register"):
        interface(path, "hlsl", 1, True)
    for altered in (
        source.replace("[[vk::push_constant]]", ""),
        source.replace("pc;", "pc : register(b0);"),
        "#ifdef OTHER\n" + source + "\n#endif",
        "cbuffer More : register(b1) { float extra; };\n" + source,
        "Texture2D myTex : register(t2);\n" + source,
        source.replace("float bias;", "uint bias;"),
    ):
        path.write_text(altered)
        with pytest.raises(InterfaceChanged):
            interface(path, "hlsl", 1, True, d3d12_cbv=OFFSET)


@pytest.mark.parametrize("shift", ["b3", "b2, space1", "b0"])
def test_generated_fallback_cannot_move(monkeypatch, shift):
    row = _row()
    source, target = row.sources
    result, launches = _run(
        monkeypatch, replace(row, sources=(source, target.replace("b2", shift)))
    )
    assert result.runtime == WARP and result.outcome == "wrong"
    assert [slot for slot, _, _ in launches] == [0, 0]


@pytest.mark.parametrize("slot", ["cb0", "cb2"])
@pytest.mark.parametrize(
    "bad",
    [
        [],
        [("cb1", "1")],
        [("cb0", "2")],
        [("cb2,space1", "1")],
        [("cb0", "1"), ("cb2", "1")],
    ],
)
def test_reflection_is_required_on_each_side(monkeypatch, slot, bad):
    result, launches = _run(monkeypatch, _row(), reflection=(slot, bad))
    assert result.unrun and not result.runtime
    assert len(launches) == 2 and all(f"cb{used}" != slot for used, _, _ in launches)
