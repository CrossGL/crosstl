"""Verify one Vulkan ray-generation caller and the fixed callable on independent bindings."""

import os
import struct

import pytest

from . import native, process, runtimes, vulkan_callable
from .test_vulkan_draw import _module

CALLER = """\
#version 460
#extension GL_EXT_ray_tracing : require
struct CallData { vec4 color; };
layout(location = 0) callableDataEXT CallData data;
layout(std430, binding = 0) buffer Result { float words[]; };
void main() {
    data.color = vec4(1.0, 2.0, 3.0, -4.0);
    executeCallableEXT(0u, 0);
    words[0] = data.color.x;
}
"""


def _job(directory, **fields):
    return (
        dict(
            directory=str(directory),
            binary="ray.spv",
            callable="fixture.spv",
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
        {"callable": 1},
        {"seed": True},
        {"seed": -1},
        {"seed": 1 << 32},
        {"vulkan_memory_model": 1},
        {"callee_entry": 1},
    ],
)
def test_callable_requires_two_modules_and_one_seed_word(tmp_path, change):
    with pytest.raises(ValueError):
        native.execute_vulkan_callable(_job(tmp_path, **change))


@pytest.mark.parametrize("selected", [False, True])
def test_cannot_substitute_a_compute_dispatch(monkeypatch, tmp_path, selected):
    def unavailable(command, **kwargs):
        assert command[1:5] == ["--callable", "ray.spv", "fixture.spv", "custom"]
        flags = ["--callee"] if selected else []
        assert command[7:] == ["c0a00000", "--vulkan-memory-model", *flags]
        return process.CommandResult(
            tuple(command), "rejected", 3, "unavailable no callable support"
        )

    monkeypatch.setattr(native, "run", unavailable)
    with pytest.raises(native.RuntimeUnavailable, match="no callable support"):
        native.execute_vulkan_callable(
            _job(tmp_path, vulkan_memory_model=True, callee_entry=selected)
        )


def test_callee_selection_is_restricted_to_callable_jobs(tmp_path):
    for selected in (False, True):
        with pytest.raises(ValueError, match="callee_entry"):
            native.execute_vulkan_miss(
                _job(tmp_path, miss="miss.spv", callee_entry=selected)
            )


@pytest.mark.parametrize(
    "output,audit",
    [(None, 136), (31, 136), (33, 136), (32, None), (32, 135), (32, 137)],
)
def test_both_callable_results_must_be_fresh_and_complete(
    monkeypatch, tmp_path, output, audit
):
    sizes = {tmp_path / "caller.bin": output, tmp_path / "callable.bin": audit}
    for path, length in zip(sizes, (32, 136)):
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
        native.execute_vulkan_callable(_job(tmp_path))


def _word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for a Vulkan callable dispatch",
)
@pytest.mark.parametrize(
    "twice,selected",
    [(False, False), (True, False), (False, True)],
    ids=("False", "True", "named-callee"),
)
def test_callable_reads_each_input_and_supplies_the_first_reply(
    tmp_path, twice, selected
):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    call = "executeCallableEXT(0u, 0);"
    source = CALLER.replace(call, call + call) if twice else CALLER
    caller = _module(
        tmp_path,
        "caller.rgen",
        source,
        environment="vulkan1.2",
        entry="main" if selected else "custom",
    )
    callee = _module(
        tmp_path,
        "fixed.rcall",
        vulkan_callable.SHADER,
        environment="vulkan1.2",
        entry="custom" if selected else "main",
    )
    seeds = (_word(9.25), _word(-5.0))
    jobs = [
        vulkan_callable.stage(
            tmp_path / str(seed),
            runtime,
            caller,
            "custom",
            callee,
            seed,
            callee_entry=selected,
        )
        for seed in seeds
    ]
    results = runtimes.execute(device, jobs, tmp_path)
    assert len(results) == len(jobs)
    for seed, job, record in zip(seeds, jobs, results):
        assert record["status"] == "executed", record
        assert record["runtime"] == runtime.id and runtime.expect in record["device"]
        assert struct.unpack("<8I", (job.parent / "caller.bin").read_bytes()) == (
            seed,
            *range(0x4E880001, 0x4E880008),
        )
        observed = struct.unpack("<34I", (job.parent / "callable.bin").read_bytes())
        sent = list(map(_word, (1.0, 2.0, 3.0, -4.0)))
        reply = [seed, _word(-12.5), _word(6.75), _word(2.5)]
        launch = [0, 0, 0, 1, 1, 1]
        expected = [seed, 2 if twice else 1, *launch, *sent, *reply]
        if twice:
            expected += [*launch, *reply, *reply]
        expected.extend(0x3C880000 + i for i in range(len(expected), 34))
        assert list(observed) == expected

    if selected:
        # A valid entry name in the wrong stage cannot select another role.
        for binary, shader, symbol, index in (
            (caller, callee, "main", 1),
            (callee, caller, "custom", 0),
        ):
            request = vulkan_callable.stage(
                tmp_path / f"mismatch-{index}",
                runtime,
                binary,
                symbol,
                shader,
                seeds[0],
                callee_entry=True,
            )
            # No stale values may survive an entry mismatch.
            for name in ("caller.bin", "callable.bin"):
                (request.parent / name).write_bytes(b"old result")
            (failure,) = runtimes.execute(device, [request], tmp_path)
            assert failure["status"] == "runtime-error", failure
            assert (
                f"mismatched callable pipeline entry at stage {index}" in failure[
                    "message"
                ]
            )
            for name in ("caller.bin", "callable.bin"):
                assert not (request.parent / name).exists()
