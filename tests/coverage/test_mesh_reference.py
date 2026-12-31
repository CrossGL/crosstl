"""A Rust mesh mismatch needs more proof than just the first bad pixel."""

import re
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools.coverage import execution, rustgpu
from tools.coverage import vulkan_draws as draws


@pytest.fixture
def mesh(tmp_path, monkeypatch):
    versions = {
        tool: "version 1"
        for tool in ("glslangValidator", "spirv-as", "spirv-dis", "spirv-val")
    }
    versions["rust-gpu"] = "rust-gpu 0.11.0 (rustc 1.99.0-nightly)"
    monkeypatch.setattr(draws.validators, "version", versions.get)
    binary, reader = tmp_path / "mesh.spv", tmp_path / "reader.spv"
    binary.write_bytes(b"mesh")
    reader.write_bytes(b"reader")
    module = draws._Module(binary, "main", False, 0, False)
    ref = draws._MeshReference(
        "shader", rustgpu.MESH_POINTS_LINES, module, reader, "mesh-points-lines"
    )
    record = dict(
        status="executed", device="llvmpipe (Mesa)", runtime="vulkan-lavapipe"
    )
    return ref, record, versions


@pytest.mark.parametrize("name", ["mesh-output-lines", "mesh-output-points"])
def test_draw_receipt_binds_both_programs_and_every_pixel(mesh, name):
    ref, record, versions = mesh
    expected = draws.expected(name, "rust").tobytes()
    blank = bytes(len(expected))
    digest = ref.receipt(name, record, expected, blank)
    assert re.fullmatch("[0-9a-f]{64}", digest)
    assert ref.receipt(name, record, expected, blank) == digest
    for other in (
        replace(ref, source="different shader"),
        replace(ref, module=replace(ref.module, symbol="different")),
        replace(ref, reader=ref.module.binary),
    ):
        assert other.receipt(name, record, expected, blank) not in ("", digest)
    changed = record | {"device": "llvmpipe (other version)"}
    assert ref.receipt(name, changed, expected, blank) not in ("", digest)
    # A second difference in the last word leaves the first bad pixel identical.
    for oracle, pixels in (
        (expected, blank[:-1] + b"\1"),
        (expected[:-1] + bytes([expected[-1] ^ 1]), blank),
    ):
        assert ref.receipt(name, record, oracle, pixels) not in ("", digest)
    for compiler, version in versions.items():
        versions[compiler] = version.replace("1", "2")
        assert ref.receipt(name, record, expected, blank) not in ("", digest)
        versions[compiler] = ""
        assert not ref.receipt(name, record, expected, blank)
        versions[compiler] = version
    ref.module.binary.write_bytes(b"another module")
    assert ref.receipt(name, record, expected, blank) not in ("", digest)


def test_mesh_proof_is_optional_and_only_on_the_failed_native_readback(
    tmp_path, mesh, monkeypatch
):
    ref, record, versions = mesh
    name = "mesh-output-lines"
    expected = draws.expected(name, "rust").tobytes()
    path = tmp_path / "pixels.bin"
    device = SimpleNamespace(id=record["runtime"], expect="llvmpipe")

    def read(label="draw-native", reference=ref, language="rust", run=record):
        return draws._readback(
            tmp_path / "job",
            run,
            label,
            {},
            name,
            device,
            language,
            reference=reference,
        )

    path.write_bytes(expected)
    assert read()["outcome"] == "preserved"
    path.write_bytes(expected[:-1])
    assert read()["outcome"] == "harness-error"
    path.write_bytes(bytes(len(expected)))
    original = read(reference=None)
    assert original["outcome"] == "diverged"
    reason = read()["comparison"]["reason"]
    assert reason.startswith(original["comparison"]["reason"] + " (mesh reference ")
    assert execution._excerpt(reason) == reason
    assert read("draw-translated")["outcome"] == "preserved"
    assert read(language="glsl") == original
    assert (
        read(run=record | {"status": "driver-rejected"})["outcome"] == "driver-rejected"
    )
    assert read(run=record | {"device": "different"})["outcome"] == "harness-error"
    for other in (
        replace(ref, source=""),
        replace(ref, route="mesh"),
        replace(ref, profile=rustgpu.MESH_CORE),
        replace(ref, reader=tmp_path / "missing"),
    ):
        assert read(reference=other) == original
    for incomplete in ("rust-gpu ? (rustc 1)", "rust-gpu 0.11.0 ()"):
        versions["rust-gpu"] = incomplete
        assert read() == original

    def interrupted(tool):
        raise subprocess.TimeoutExpired(tool, 1)

    monkeypatch.setattr(draws.validators, "version", interrupted)
    assert read() == original
