"""Native fragment receipts identify the complete failing draw."""

import re
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools.coverage import vulkan_draws as draws


@pytest.mark.parametrize("name", draws.DEPTH_DRAWS)
def test_only_the_same_native_draw_can_explain_a_depth_mismatch(
    name, tmp_path, monkeypatch
):
    versions = {
        name: "version 1"
        for name in ("glslangValidator", "spirv-dis", "spirv-as", "spirv-val")
    }
    monkeypatch.setattr(draws.validators, "version", versions.get)
    vertex, fragment = tmp_path / "fixed.spv", tmp_path / "original.spv"
    vertex.write_bytes(b"vertex")
    fragment.write_bytes(b"fragment")
    module = draws._Module(fragment, "main", False, 0, False)
    ref = draws._FragmentReference("gles", "native source", "", module, vertex)
    runtime = SimpleNamespace(id="vulkan-lavapipe", expect="llvmpipe")
    record = dict(status="executed", runtime=runtime.id, device="llvmpipe (Mesa)")
    expected = draws.expected(name)
    bad = expected.copy()
    bad[64] = 0x3EC00000
    assert bad[64] != expected[64]

    def read(reference=ref, data=bad, key="0-native", device=record):
        (tmp_path / "pixels.bin").write_bytes(data.tobytes())
        return draws._readback(
            tmp_path / "job.json",
            device,
            key,
            {},
            name,
            runtime,
            "gles",
            reference=reference,
        )

    def reason(*args, **kwargs):
        item = read(*args, **kwargs)
        assert item["outcome"] == "diverged"
        return item["comparison"]["reason"]

    original = reason(None)
    complete = reason()
    assert complete.startswith(original)
    assert re.fullmatch(
        rf" \(Vulkan fragment reference gles {name} [0-9a-f]{{64}}\)",
        complete[len(original) :],
    )
    assert reason() == complete
    for unproven in (
        replace(ref, source=""),
        replace(ref, profile="unrelated"),
        replace(ref, language="glsl"),
        replace(ref, module=replace(module, symbol="")),
    ):
        assert reason(unproven) == original
    assert read(data=expected)["outcome"] == "preserved"
    assert read(key="0-translated")["outcome"] == "preserved"
    assert read(data=bad[:-1])["outcome"] == "harness-error"
    for other in (
        replace(ref, source="different"),
        replace(ref, module=replace(module, symbol="another")),
        replace(ref, vertex=fragment),
    ):
        assert reason(other) not in (original, complete)
    assert reason(device=record | {"device": "llvmpipe (other)"}) not in (
        original,
        complete,
    )
    different = bad.copy()
    different[-1] ^= 1
    assert reason(data=different) not in (original, complete)
    color = bad.copy()
    color[0] ^= 1
    assert reason(data=color) == reason(None, data=color)
    for compiler in versions:
        versions[compiler] = "version 2"
        assert reason() not in (original, complete)
        versions[compiler] = ""
        assert reason() == original
        versions[compiler] = "version 1"
    fragment.write_bytes(b"changed")
    assert reason() not in (original, complete)
    fragment.unlink()
    assert reason() == original

    def interrupted(tool):
        raise subprocess.TimeoutExpired(tool, 1)

    monkeypatch.setattr(draws.validators, "version", interrupted)
    assert reason() == original


@pytest.mark.parametrize("name", draws.DEPTH_DRAWS)
def test_two_depth_receipts_require_a_verified_source_and_a_complete_result(
    monkeypatch, tmp_path, name
):
    monkeypatch.setattr(draws.validators, "version", lambda _: "pinned version")
    vertex, fragment = tmp_path / "input.vert.spv", tmp_path / "original.frag.spv"
    vertex.write_bytes(b"fixed")
    fragment.write_bytes(b"original")
    module = draws._Module(fragment, "main", False, 0, False)
    ref = draws._FragmentReference("glsl", "source", "", module, vertex)
    row = SimpleNamespace(
        feature=SimpleNamespace(name=name, language="glsl"),
        sources=("source", "target"),
        into="gles",
    )
    device = "vulkan-lavapipe"
    driver = {"runtime": device, "status": "executed", "device": "llvmpipe (Mesa)"}
    preserved = dict(outcome="preserved", execution=driver, runtime=device)
    source = draws.expected(name)
    target = source.copy()
    target[64] ^= 1

    def proof(
        before=source, after=target, original=preserved, result=preserved, identity=ref
    ):
        records = {"00000-native": dict(original), "00000-translated": dict(result)}
        outputs = {"00000-native": before, "00000-translated": after}
        identity.translated(row, 0, records, outputs)
        return records["00000-translated"].get("depth_receipt", "")

    first = proof()
    assert first.startswith(f"Vulkan depth comparison glsl to gles {name} ")
    assert proof() == first
    later = target.copy()
    later[79] ^= 1
    second = proof(after=later)
    assert second.partition(", result ")[0] == first.partition(", result ")[0]
    assert second.partition(", result ")[2] != first.partition(", result ")[2]
    assert not proof(after=source)
    assert not proof(before=target, after=later)
    assert not proof(after=later[:-1])
    assert not proof(identity=replace(ref, source="another input"))
    color = target.copy()
    color[1] ^= 1
    assert not proof(after=color)
    for unverified in (
        preserved | {"outcome": "unavailable"},
        preserved | {"runtime": "d3d12-warp"},
        preserved | {"execution": driver | {"status": "timeout"}},
        preserved | {"execution": driver | {"device": "another driver"}},
    ):
        assert not proof(original=unverified)
        assert not proof(result=unverified)
    vertex.unlink()
    assert not proof()
