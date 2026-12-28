"""Run Slang's aligned word accesses with a real device address in a uniform buffer."""

import os
import re
import struct
import subprocess

import pytest

from tests.conformance.runtimes import provision
from tools.coverage import features, probes, runner

pytestmark = pytest.mark.skipif(
    os.getenv("CROSSTL_COVERAGE_CHECK_SLANG_ADDRESSES") != "1",
    reason="Linux coverage provides the pinned Slang module, compiler and host lavapipe",
)


@pytest.fixture(scope="module")
def catalog():
    return {feature.name: feature for feature in features.load("slang", offline=True)}


def _run(args, **kwargs):
    result = subprocess.run(args, capture_output=True, text=True, timeout=60, **kwargs)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def _dispatch(tmp_path, env, binary, bindings, load, value):
    # The first address is that of the first argument. Set 1 skips slots 0 and 1 and reuses
    # binding number 2 from set 0, so the runner must distinguish both (set, binding) pairs.
    memory, data, output = (tmp_path / name for name in ("memory", "data", "output"))
    sentinel = value ^ 0xF1234567
    guard = struct.pack("<8I", *range(100, 108))
    memory.write_bytes(struct.pack("<I", value) + guard)
    data.write_bytes(struct.pack("<I", sentinel) + guard)
    output.write_bytes(struct.pack("<I", 0xCCCCCCCC) + guard)
    addresses, inp, out = bindings
    status = _run(
        [
            env["CROSSTL_CONFORMANCE_VKRUN"],
            binary,
            "main",
            "1",
            "1",
            "1",
            f"1.2:inout:{memory}",
            f"{addresses}:uniform-addresses:-",
            f"{inp}:in:{data}",
            f"{out}:inout:{output}",
        ],
        env=env,
    )
    assert status.startswith("ok"), status
    assert memory.read_bytes() == struct.pack("<I", value if load else sentinel) + guard
    assert output.read_bytes() == struct.pack("<I", value if load else 0) + guard


@pytest.mark.parametrize("name", ["loadAligned", "storeAligned"])
def test_aligned_word_reaches_the_pointed_to_memory(tmp_path, catalog, name):
    runtime = provision("vulkan-lavapipe")
    assert runtime.available and runtime.mode == "host", runtime.reason
    native = probes.build(catalog[name], "slang")
    crossgl = probes.build(catalog[name], "crossgl")
    generated = runner.translate(crossgl.source, crossgl.suffix, "slang", "cgl")
    imported = runner.translate(native.source, native.suffix, "cgl", "slang")
    roundtrip = runner.translate(imported, ".cgl", "slang", "cgl")
    assert f"{name}<4>" in native.source and f"{name}<4>" in generated
    # The round trip makes the global block explicit. Its pointer must
    # remain at the native binding, ahead of both storage buffers.
    load = name == "loadAligned"
    bindings = (0, 1, 2)
    for source in (native.source, generated, roundtrip):
        shader, binary = tmp_path / "probe.slang", tmp_path / "probe.spv"
        shader.write_text(source)
        _run(
            [
                "slangc",
                shader,
                "-entry",
                "main",
                "-stage",
                "compute",
                "-target",
                "spirv",
                "-o",
                binary,
            ]
        )
        _run(["spirv-val", "--target-env", "vulkan1.2", binary])
        assembly = _run(["spirv-dis", binary])
        addresses, inp, out = bindings
        # slangc names its implicit block globalParams and preserves the
        # explicit block's name. Identify the actual uniform by storage class.
        (block,) = re.findall(
            r"^ *(%\S+) = OpVariable %\S+ Uniform$", assembly, re.MULTILINE
        )
        assert f"OpDecorate {block} DescriptorSet 0" in assembly
        assert f"OpDecorate {block} Binding {addresses}" in assembly
        assert f"OpDecorate %outp Binding {out}" in assembly
        if not load:
            assert f"OpDecorate %iin Binding {inp}" in assembly
        op = "OpLoad" if load else "OpStore"
        assert re.search(rf"{op} .* Aligned 4\b", assembly)
        for value in (0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x1234EA7B):
            _dispatch(tmp_path, dict(runtime.env), binary, bindings, load, value)


@pytest.mark.parametrize(
    "inputs,message",
    [
        (["-1:uniform-addresses:-"], "bad descriptor binding"),
        (["2.3.4:addresses:-"], "bad descriptor binding"),
        (["4294967295.0:addresses:-"], "bad descriptor binding"),
        (["0.4294967296:addresses:-"], "bad descriptor binding"),
        (["0:address:-"], "bad buffer mode"),
        (
            ["0:addresses:-", "0.0:uniform-addresses:-"],
            "duplicate descriptor binding 0.0",
        ),
        (
            ["res:manifest", "1.2:uniform-addresses:-"],
            "duplicate descriptor binding 1.2",
        ),
    ],
)
def test_invalid_descriptor_arguments_fail_before_vulkan(tmp_path, inputs, message):
    runtime = provision("vulkan-lavapipe")
    assert runtime.available and runtime.mode == "host", runtime.reason
    (tmp_path / "manifest").write_text("1 2 0 1 0 0 0 1 1 1 1 1 1 0 -\n")
    result = subprocess.run(
        [
            dict(runtime.env)["CROSSTL_CONFORMANCE_VKRUN"],
            "absent.spv",
            "main",
            "1",
            "1",
            "1",
            *inputs,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 1
    assert message in result.stdout
