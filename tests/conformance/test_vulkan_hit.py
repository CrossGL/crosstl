"""Observe a hit group with an independent miss control."""

import json
import os
import struct

import pytest

from . import native, process, runtimes, vulkan_hit
from .test_vulkan_draw import _module

REPORT = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct Attributes { vec3 normal; };
hitAttributeEXT Attributes attributes;
void main() {
    attributes.normal = vec3(0.0, 0.0, 1.0);
    reportIntersectionEXT(1.0, 0u);
}
"""

ATTRIBUTES = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct Attributes { vec3 normal; };
hitAttributeEXT Attributes attributes;
struct Payload { vec4 color; };
layout(location = 0) rayPayloadInEXT Payload payload;
void main() {
    payload.color = vec4(attributes.normal, 1.0);
}
"""


def _job(tmp_path, stage="report", **options):
    job = vulkan_hit.launch(
        tmp_path / "run",
        runtimes.RUNTIMES["vulkan-lavapipe"],
        "caller",
        "miss",
        "intersection",
        "closest",
        "custom",
        0xC0A00000,
        stage=stage,
        **options,
    )
    return json.loads(job.read_text())


@pytest.mark.parametrize(
    "change",
    [
        {"stage": "miss"},
        {"stage": False},
        {"any_hit": "other"},
        {"stage": "any"},
        {"stage": "closest"},
        {"binary": None},
        {"miss": 1},
        {"intersection": ""},
        {"closest": False},
        {"entry": ""},
        {"seed": True},
        {"scene_first": True},
        {"ray_query": 1},
        {"reflected": 1},
        {"stage": "attributes", "indexed": 1},
        {"indexed": True},
        {"stage": "attributes", "grid": 1},
        {"grid": True},
        {"stage": "attributes", "grid": True, "indexed": True},
        {"stage": "attributes", "grid": True, "reflected": True},
        {"stage": "attributes", "indexed": True, "reflected": True},
        {"vulkan_memory_model": None},
    ],
)
def test_procedural_launch_requires_four_modules_and_one_hit_entry(tmp_path, change):
    with pytest.raises(ValueError):
        native.execute_vulkan_hit(_job(tmp_path) | change)


@pytest.mark.parametrize("stage", ["any", "closest"])
def test_triangle_launch_uses_two_hit_stages_and_a_masked_miss(
    tmp_path, monkeypatch, stage
):
    job = _job(tmp_path, stage=stage)
    assert "intersection" not in job
    job["any_hit"] = "any-hit"
    for change in (
        {"any_hit": ""},
        {"closest": False},
        {"intersection": "extra"},
        {"reflected": True},
        {"indexed": True},
        {"grid": True},
        {"ray_query": True},
        {"stage": "report"},
    ):
        with pytest.raises(ValueError):
            native.execute_vulkan_hit(job | change)
    for option in ("reflected", "indexed", "grid", "ray_query"):
        with pytest.raises(ValueError, match="triangle scene"):
            _job(tmp_path, stage=stage, **{option: True})

    def launch(record, args):
        assert args[1:5] == [f"--ray-{stage}", "caller", "miss", "custom"]
        assert args[7:] == ["c0a00000", "any-hit", "closest"]
        assert args[6].name == stage + ".bin"
        args[5].write_bytes(bytes(48))
        args[6].write_bytes(bytes(136))
        return "triangle"

    monkeypatch.setattr(native, "_run_vulkan", launch)
    assert native.execute_vulkan_hit(job) == "triangle"


@pytest.mark.parametrize(
    "stage,options,extra",
    [
        ("report", {"reflected": False}, []),
        ("report", {"reflected": True}, ["--reflect-instance"]),
        ("attributes", {"indexed": True}, ["--indexed-hit"]),
        ("attributes", {"grid": True}, ["--dispatch-grid"]),
    ],
)
def test_missing_ray_support_cannot_fall_back_to_a_miss(
    monkeypatch, tmp_path, stage, options, extra
):
    def unavailable(command, **kwargs):
        assert command[1:5] == [f"--ray-{stage}", "caller", "miss", "custom"]
        assert (
            command[7:]
            == [
                "c0a00000",
                "intersection",
                "closest",
                "--vulkan-memory-model",
                "--ray-query",
            ]
            + extra
        )
        return process.CommandResult(
            tuple(command),
            "rejected",
            3,
            "unavailable insufficient procedural ray or hit attribute limits",
        )

    monkeypatch.setattr(native, "run", unavailable)
    with pytest.raises(native.RuntimeUnavailable, match="hit attribute"):
        native.execute_vulkan_hit(
            _job(
                tmp_path,
                stage=stage,
                vulkan_memory_model=True,
                ray_query=True,
                **options,
            )
        )


@pytest.mark.parametrize(
    "output,audit",
    [(None, 136), (32, 136), (47, 136), (49, 136), (48, None), (48, 135), (48, 137)],
)
def test_procedural_launch_requires_exact_fresh_results(
    monkeypatch, tmp_path, output, audit
):
    job = _job(tmp_path)
    root = tmp_path / "run"
    sizes = {root / "caller.bin": output, root / "report.bin": audit}
    for path, length in zip(sizes, (48, 136)):
        path.write_bytes(bytes(length))

    def incomplete(job, args):
        assert args[5:7] == list(sizes)
        assert args[7:] == ["c0a00000", "intersection", "closest"]
        for path, length in sizes.items():
            assert not path.exists()
            if length is not None:
                path.write_bytes(bytes(length))
        return {}

    monkeypatch.setattr(native, "_run_vulkan", incomplete)
    with pytest.raises(RuntimeError, match="Vulkan words"):
        native.execute_vulkan_hit(job)


def _word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _check_result(job, stage, case, seed):
    miss = (-17.25, 3.75, 21.625, -1.0)
    no_hit = case in ("masked", "missing")
    if stage == "report":
        normal = (-0.0 if case == "zero" else 0.0, 0.0, 1.0)
        result = (*normal, seed)
        kind = 71 if case == "kind" else 0
    else:
        normal = (seed, 12.5, -6.75) if seed < 0 else (seed, -12.5, 6.75)
        result = (*normal, 1.0)
        kind = 29
        if case == "swap":
            result = (*reversed(normal), 1.0)
        elif case == "untouched":
            result = (-13.5, 12.0, 5.5, 9.125)
    if no_hit:
        result = miss
    expected = list(map(_word, (*result, *miss))) + list(range(0x4E880008, 0x4E88000C))
    assert (
        list(struct.unpack("<12I", (job.parent / "caller.bin").read_bytes()))
        == expected
    )

    # Changing either the reported distance or the hit kind leaves every
    # caller word unchanged. Verify both against the fixed closest-hit log.
    audit = [0x3C880000 + i for i in range(34)]
    audit[0] = _word(seed)
    audit[1] = int(not no_hit)
    audit[16] = 2 if no_hit else 1
    if no_hit:
        audit[17:23] = [0, 0, 0, 2, 1, 1]
    else:
        audit[2:11] = [0, 0, 0, 2, 1, 1, 37, 0, 0]
        audit[11:14] = map(_word, normal)
        audit[14] = _word(1.25 if case == "distance" else 1.0)
        audit[15] = kind
    audit[23:29] = [1, 0, 0, 2, 1, 1]
    observed = struct.unpack("<34I", (job.parent / f"{stage}.bin").read_bytes())
    assert list(observed) == audit


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for a Vulkan procedural ray dispatch",
)
@pytest.mark.parametrize(
    "stage,case",
    [("report", case) for case in ("hit", "missing", "kind", "distance", "zero")]
    + [("attributes", case) for case in ("hit", "masked", "swap", "untouched")],
)
def test_procedural_hit_captures_result_and_masked_miss(tmp_path, stage, case):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    caller = vulkan_hit.CALLER
    if case == "masked":
        caller = caller.replace("0xffu", "0u")
    primary = REPORT if stage == "report" else ATTRIBUTES
    if case == "missing":
        primary = primary.replace("reportIntersectionEXT(1.0, 0u);", "")
    elif case == "kind":
        primary = primary.replace("1.0, 0u);", "1.0, 71u);")
    elif case == "distance":
        primary = primary.replace("1.0, 0u);", "1.25, 0u);")
    elif case == "zero":
        primary = primary.replace("vec3(0.0,", "vec3(-0.0,")
    elif case == "swap":
        primary = primary.replace("attributes.normal,", "attributes.normal.zyx,")
    elif case == "untouched":
        primary = primary.replace("payload.color = vec4(attributes.normal, 1.0);", "")

    def module(name, source, selected=False):
        return _module(
            tmp_path,
            name,
            source,
            environment="vulkan1.2",
            entry="custom" if selected else "main",
        )

    modules = (
        module("trace.rgen", caller),
        module("fixed.rmiss", vulkan_hit.MISS),
        module(
            "hit.rint",
            primary if stage == "report" else vulkan_hit.INTERSECTION,
            stage == "report",
        ),
        module(
            "hit.rchit",
            primary if stage == "attributes" else vulkan_hit.CLOSEST,
            stage == "attributes",
        ),
    )
    seeds = (9.25, -5.0)
    jobs = [
        vulkan_hit.launch(
            tmp_path / str(seed), runtime, *modules, "custom", _word(seed), stage=stage
        )
        for seed in seeds
    ]
    results = runtimes.execute(device, jobs, tmp_path)
    for value, job, record in zip(seeds, jobs, results, strict=True):
        assert record["status"] == "executed", record
        assert record["runtime"] == runtime.id and runtime.expect in record["device"]
        _check_result(job, stage, case, value)
