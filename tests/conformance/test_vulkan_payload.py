"""A fixed Vulkan miss shader can audit a ray-generation entry independently."""

import json
import os
import struct

import pytest

from . import native, process, runtimes, vulkan_miss
from .test_vulkan_draw import _module

RAYGEN = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct Payload { vec4 color; };
layout(location = 0) rayPayloadEXT Payload payload;
layout(binding = 1) uniform accelerationStructureEXT scene;
layout(std430, binding = 0) buffer Output { float outp[]; };
void trace() {
    traceRayEXT(scene, gl_RayFlagsOpaqueEXT, 0xff, 0u, 1u, 0u,
                vec3(0.25, -3.0, 2.0), 0.5, vec3(0.0, 1.0, 0.0), 42.0, 0);
}
void main() {
    payload.color = vec4(-6.0, 4.0, 5.0, 8.0);
    trace();
    outp[0] = payload.color.x;
}
"""


def _job(tmp_path, **options):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    path = vulkan_miss.payload(
        tmp_path / "run",
        runtime,
        "primary",
        "custom",
        "observer",
        0xC0A00000,
        **options,
    )
    return json.loads(path.read_text())


@pytest.mark.parametrize(
    "change",
    [
        {"entry": ""},
        {"binary": None},
        {"miss": ""},
        {"seed": False},
        {"scene_first": 1},
        {"ray_query": None},
        {"reflected": True},
        {"indexed": True},
        {"grid": True},
        {"vulkan_memory_model": "yes"},
    ],
)
def test_payload_validates_both_modules_and_all_options(tmp_path, change):
    with pytest.raises(ValueError):
        native.execute_vulkan_payload(_job(tmp_path) | change)


@pytest.mark.parametrize("option", ["scene_first", "ray_query"])
def test_payload_options_are_not_miss_record_options(tmp_path, option):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    path = vulkan_miss.stage(
        tmp_path / "run", runtime, "fixed", "custom", "miss", 0xC0A00000
    )
    with pytest.raises(ValueError, match=option):
        native.execute_vulkan_miss(json.loads(path.read_text()) | {option: True})


def test_payload_requires_declared_device_features(monkeypatch, tmp_path):
    def unavailable(command, **kwargs):
        assert command[1:5] == ["--ray-payload", "primary", "observer", "custom"]
        assert command[7:] == [
            "c0a00000",
            "--vulkan-memory-model",
            "--scene-first",
            "--ray-query",
        ]
        return process.CommandResult(
            tuple(command), "rejected", 3, "unavailable no rayQuery"
        )

    monkeypatch.setattr(native, "run", unavailable)
    with pytest.raises(native.RuntimeUnavailable, match="rayQuery"):
        native.execute_vulkan_payload(
            _job(tmp_path, vulkan_memory_model=True, scene_first=True, ray_query=True)
        )


@pytest.mark.parametrize(
    "output,audit",
    [(None, 136), (31, 136), (33, 136), (48, 136), (32, None), (32, 135), (32, 137)],
)
def test_payload_requires_fresh_caller_and_observer_words(
    monkeypatch, tmp_path, output, audit
):
    job = _job(tmp_path)
    root = tmp_path / "run"
    sizes = {root / "caller.bin": output, root / "payload.bin": audit}
    for path, length in zip(sizes, (32, 136)):
        path.write_bytes(bytes(length))

    def incomplete(job, args):
        assert args[5:7] == list(sizes)
        assert args[7:] == ["c0a00000"]
        for path, length in sizes.items():
            assert not path.exists()
            if length is not None:
                path.write_bytes(bytes(length))
        return {}

    monkeypatch.setattr(native, "_run_vulkan", incomplete)
    with pytest.raises(RuntimeError, match="Vulkan words"):
        native.execute_vulkan_payload(job)


def _word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for a Vulkan ray payload dispatch",
)
@pytest.mark.parametrize("case", ["default", "alternate", "twice", "missing", "wrong"])
def test_payload_exposes_every_ray_parameter_and_the_returned_lane(tmp_path, case):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    caller = RAYGEN
    if case == "alternate":
        caller = caller.replace("binding = 1)", "binding = 0)").replace(
            "std430, binding = 0", "std430, binding = 1"
        )
    if case == "twice":
        # Keep the first result in the output. Only the observer can detect
        # the extra invocation and must preserve the first incoming payload.
        caller = caller.replace("payload.color.x;", "payload.color.x; trace();")
    if case == "missing":
        caller = caller.replace("    trace();", "")
    if case == "wrong":
        caller = caller.replace("payload.color.x;", "payload.color.y;")
    primary = _module(
        tmp_path, "custom.rgen", caller, environment="vulkan1.2", entry="custom"
    )
    fixed = _module(
        tmp_path, "fixed.rmiss", vulkan_miss.OBSERVER, environment="vulkan1.2"
    )
    seeds = (9.25, -5.0)
    jobs = [
        vulkan_miss.payload(
            tmp_path / str(seed),
            runtime,
            primary,
            "custom",
            fixed,
            _word(seed),
            scene_first=case == "alternate",
            ray_query=case == "alternate",
        )
        for seed in seeds
    ]
    results = runtimes.execute(device, jobs, tmp_path)
    for value, job, record in zip(seeds, jobs, results, strict=True):
        assert record["status"] == "executed", record
        assert record["runtime"] == runtime.id and runtime.expect in record["device"]
        chosen = {"missing": -6.0, "wrong": -12.5}.get(case, value)
        output = struct.unpack("<8I", (job.parent / "caller.bin").read_bytes())
        assert output == (_word(chosen), *range(0x4E880001, 0x4E880008))
        count = {"missing": 0, "twice": 2}.get(case, 1)
        expected = [_word(value), count]
        if count:
            expected.extend([0, 0, 0, 1, 1, 1])
            expected.extend(map(_word, (-6.0, 4.0, 5.0, 8.0)))
            expected.extend(map(_word, (value, -12.5, 6.75, 2.5)))
            expected.extend(map(_word, (0.25, -3.0, 2.0, 0.0, 1.0, 0.0, 0.5, 42.0)))
            expected.append(1)  # gl_RayFlagsOpaqueEXT
        expected.extend(0x3C880000 + i for i in range(len(expected), 34))
        observed = struct.unpack("<34I", (job.parent / "payload.bin").read_bytes())
        assert list(observed) == expected
