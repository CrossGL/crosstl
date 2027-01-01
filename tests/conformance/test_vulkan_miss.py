"""Read distinct miss records from the same shader group in a single launch."""

import os
import struct

import pytest

from . import native, process, runtimes, vulkan_miss
from .test_vulkan_draw import _module

MISS = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct Payload { vec4 color; };
layout(location = 0) rayPayloadInEXT Payload payload;
layout(shaderRecordEXT, std430) buffer Record { vec4 color; } record;
void main() { payload.color = record.color; }
"""


def _job(directory, **fields):
    return (
        dict(
            directory=str(directory),
            binary="ray.spv",
            miss="miss.spv",
            entry="custom",
            seed=0xC0A00000,
        )
        | fields
    )


@pytest.mark.parametrize(
    "change",
    [
        {"entry": ""},
        {"binary": None},
        {"miss": ""},
        {"seed": True},
        {"seed": -1},
        {"seed": 1 << 32},
        {"vulkan_memory_model": 1},
    ],
)
def test_miss_requires_two_modules_and_one_seed_word(tmp_path, change):
    with pytest.raises(ValueError):
        native.execute_vulkan_miss(_job(tmp_path, **change))


def test_miss_requires_acceleration_structure_support(monkeypatch, tmp_path):
    def unavailable(command, **kwargs):
        assert command[1:5] == ["--ray-miss", "ray.spv", "miss.spv", "custom"]
        assert command[7:] == ["c0a00000", "--vulkan-memory-model"]
        return process.CommandResult(
            tuple(command), "rejected", 3, "unavailable no acceleration structures"
        )

    monkeypatch.setattr(native, "run", unavailable)
    with pytest.raises(native.RuntimeUnavailable, match="no acceleration structures"):
        native.execute_vulkan_miss(_job(tmp_path, vulkan_memory_model=True))


@pytest.mark.parametrize(
    "output,audit",
    [(None, 136), (47, 136), (49, 136), (32, 136), (48, None), (48, 135), (48, 137)],
)
def test_miss_needs_fresh_results_for_both_rays(monkeypatch, tmp_path, output, audit):
    sizes = {tmp_path / "caller.bin": output, tmp_path / "miss.bin": audit}
    for path, length in zip(sizes, (48, 136)):
        path.write_bytes(bytes(length))

    def incomplete(job, args):
        assert args[5:7] == list(sizes)
        for path, length in sizes.items():
            assert not path.exists()
            if length is not None:
                path.write_bytes(bytes(length))
        return {}

    monkeypatch.setattr(native, "_run_vulkan", incomplete)
    with pytest.raises(RuntimeError, match="Vulkan words"):
        native.execute_vulkan_miss(_job(tmp_path))


def _word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for a Vulkan miss dispatch",
)
@pytest.mark.parametrize("case", ["both", "first", "reverse"])
def test_miss_selects_the_requested_record_and_returns_every_lane(tmp_path, case):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    caller = vulkan_miss.CALLER
    shader = MISS
    if case == "first":
        caller = caller.replace("1u, slot,", "1u, 0u,")
    if case == "reverse":
        shader = shader.replace("= record.color;", "= record.color.wzyx;")
    raygen = _module(tmp_path, "fixed.rgen", caller, environment="vulkan1.2")
    miss = _module(
        tmp_path, "selected.rmiss", shader, environment="vulkan1.2", entry="custom"
    )
    seeds = (9.25, -5.0)
    jobs = [
        vulkan_miss.stage(
            tmp_path / str(seed), runtime, raygen, "custom", miss, _word(seed)
        )
        for seed in seeds
    ]
    results = runtimes.execute(device, jobs, tmp_path)
    for value, job, record in zip(seeds, jobs, results, strict=True):
        assert record["status"] == "executed", record
        assert record["runtime"] == runtime.id and runtime.expect in record["device"]
        sign = 1 if value > 0 else -1
        colors = [
            [value, sign * -12.5, sign * 6.75, sign * 2.5],
            [sign * -6.5, sign * 8.25, sign * -2.8125, sign * 13.5],
        ]
        if case == "first":
            colors[1] = colors[0]
        if case == "reverse":
            colors = [color[::-1] for color in colors]
        output = struct.unpack("<12I", (job.parent / "caller.bin").read_bytes())
        assert output == (
            *map(_word, colors[0] + colors[1]),
            *range(0x4E880008, 0x4E88000C),
        )
        expected = [_word(value), 2]
        for slot, color in enumerate(colors):
            expected.extend([slot, 0, 0, 2, 1, 1])
            expected.extend(map(_word, (-63.0, 32.0, 19.0, -21.0)))
            expected.extend(map(_word, color))
        expected.extend(range(0x3C88001E, 0x3C880022))
        observed = struct.unpack("<34I", (job.parent / "miss.bin").read_bytes())
        assert list(observed) == expected
