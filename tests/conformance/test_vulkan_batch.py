"""Exercise the lavapipe host worker and both deadlines without requiring a GPU."""

import json
import os
import socket
import sys
import time
from pathlib import Path

import pytest

from . import runtimes, vulkan_batch, vulkan_draw

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux host worker")
RUNTIME = runtimes.RUNTIMES["vulkan-lavapipe"]


@pytest.fixture
def host(tmp_path):
    runner = tmp_path / "test runner"
    runner.write_text("""#!/bin/sh
set -eu
echo "$PPID $$ $LP_NUM_THREADS" >> "$LOG"
case "$1" in
    --draw)
        case "$4" in
            missing) ;;
            stall) exec sleep 30 ;;
            *) head -c 256 /dev/zero > "$5" ;;
        esac ;;
esac
printf 'ok\\ndevice=llvmpipe\\ndriver=mesa\\n'
""")
    runner.chmod(0o700)
    env = (
        ("CROSSTL_CONFORMANCE_VKRUN", str(runner)),
        ("LOG", str(tmp_path / "launches")),
        ("LP_NUM_THREADS", "2"),
    )
    return runtimes.Provision(RUNTIME.id, "spirv", True, "host", env=env)


def _draw(directory, entry="main"):
    return vulkan_draw.stage(directory, RUNTIME, "vert", "frag", entry, 1)


def _launches(root):
    return [
        tuple(map(int, line.split()))
        for line in (root / "launches").read_text().splitlines()
    ]


def test_driver_and_files_are_fresh_on_every_draw(host, tmp_path):
    good = _draw(tmp_path / "one")
    missing = _draw(tmp_path / "two", "missing")
    stale = missing.parent / "pixels.bin"
    stale.write_bytes(bytes(256))
    receipt = missing.with_suffix(".result.json")
    receipt.write_text('{"status":"executed"}')
    ok, error = runtimes.execute(host, [good, missing], tmp_path)
    assert ok["status"] == "executed"
    assert error["status"] == "runtime-error" and "incomplete" in error["message"]
    assert json.loads(receipt.read_text()) == error and not stale.exists()
    (worker, first, _), (again, second, _) = _launches(tmp_path)
    assert worker == again and first != second
    assert not Path(f"/proc/{worker}").exists()


def test_dispatch_and_batch_environment_are_independent(host, tmp_path):
    compute = tmp_path / "compute.json"
    compute.write_text(
        json.dumps(
            dict(
                operation="execute",
                runtime=RUNTIME.id,
                adapter="vulkan",
                directory=str(tmp_path),
                entry="main",
                binary="compute",
                expect="llvmpipe",
                bindings=[0, 1],
                group=[1, 1, 1],
                threads=1,
                ordered=True,
            )
        )
    )
    draw = _draw(tmp_path / "draw")
    other = runtimes.Provision(
        RUNTIME.id, "spirv", True, "host", env=host.env + (("LP_NUM_THREADS", "3"),)
    )
    for device in (host, other):
        results = runtimes.execute(device, [compute, draw], tmp_path)
        assert [result["status"] for result in results] == ["executed"] * 2
    launches = _launches(tmp_path)
    assert [threads for _, _, threads in launches] == [0, 2, 0, 3]
    assert launches[0][0] != launches[2][0]


def test_worker_failure_is_not_retried_or_reused(host, tmp_path):
    invalid = tmp_path / "rejected.json"
    invalid.write_text('{"operation": "translate"}')
    stale = invalid.with_suffix(".result.json")
    stale.write_text('{"status":"executed"}')
    before, rejected, after = runtimes.execute(
        host, [_draw(tmp_path / "first"), invalid, _draw(tmp_path / "last")], tmp_path
    )
    assert before["status"] == after["status"] == "executed"
    assert rejected["status"] == "worker-error" and not stale.exists()
    assert "Expected a host lavapipe execution" in rejected["process"]["log"]
    first, last = _launches(tmp_path)
    assert first[0] != last[0]


@pytest.mark.parametrize("native", [True, False])
def test_timeout_reaps_both_processes_before_next_job(host, tmp_path, native):
    stall = _draw(tmp_path / "stall", "stall")
    if native:
        stall.write_text(json.dumps({**json.loads(stall.read_text()), "timeout": 0.5}))
    env = {**os.environ, **dict(host.env), "PYTHONPATH": str(runtimes.REPOSITORY)}
    error, ok = vulkan_batch.execute([stall, _draw(tmp_path / "next")], env, timeout=2)
    assert error["status"] == "timeout" and ok["status"] == "executed"
    assert ("vkrun exceeded" in error.get("message", "")) is native
    (worker, runner, _), (fresh, _, _) = _launches(tmp_path)
    assert worker != fresh
    assert all(not Path(f"/proc/{pid}").exists() for pid in (runner, worker, fresh))


@pytest.mark.parametrize(
    "reply", [b"", b"{", b'{"status":"wrong"}', b'{"status":"executed"}']
)
def test_reject_mismatched_or_invalid_protocol(reply, monkeypatch):
    token = bytes(vulkan_batch._TOKEN_BYTES)
    monkeypatch.setattr(os, "urandom", lambda _: token)
    channel, client = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with channel, client:
        client.sendall(token + reply if reply else b"stale-token")
        with pytest.raises(ValueError):
            vulkan_batch._dispatch(channel, "job", time.monotonic() + 1)


def test_singletons_and_custom_deadlines_keep_the_isolated_worker(
    host, tmp_path, monkeypatch
):
    def unexpected_batch(*args):
        pytest.fail("Unexpected shared metadata worker")

    monkeypatch.setattr(vulkan_batch, "execute", unexpected_batch)
    job = _draw(tmp_path / "one")
    other = _draw(tmp_path / "two")
    assert runtimes.execute(host, [job], tmp_path)[0]["status"] == "executed"
    results = runtimes.execute(host, [job, other], tmp_path, timeout=15)
    assert [item["status"] for item in results] == ["executed", "executed"]
    assert len({pid for pid, _, _ in _launches(tmp_path)}) == 3
