"""Amortize Python startup within one Linux host lavapipe batch.

Only the metadata worker persists. Each Vulkan dispatch still runs in a new
vkrun process group with its own native deadline, bindings and readbacks.
"""

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from .process import CommandResult

_LIMIT = 65536
_TOKEN_BYTES = 16


def _terminate(_signum, _frame):
    # Unwind process.run so it kills and reaps an in-flight native process.
    raise SystemExit(1)


def _serve(channel):
    from .worker import execute_job

    signal.signal(signal.SIGTERM, _terminate)
    while packet := channel.recv(_LIMIT):
        token, path = packet[:_TOKEN_BYTES], packet[_TOKEN_BYTES:]
        job = json.loads(Path(os.fsdecode(path)).read_text())
        if (
            job["operation"] != "execute"
            or job["adapter"]
            not in (
                "vulkan",
                "vulkan_draw",
                "vulkan_callable",
                "vulkan_miss",
                "vulkan_payload",
                "vulkan_hit",
            )
            or job["runtime"] != "vulkan-lavapipe"
        ):
            raise ValueError("Expected a host lavapipe execution")
        result = execute_job(job)
        channel.sendall(token + json.dumps(result).encode())


@contextmanager
def _worker(env):
    channel, client = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with channel, client, tempfile.TemporaryFile() as log:
        fd = client.fileno()
        child = subprocess.Popen(
            [sys.executable, "-m", "tests.conformance.vulkan_batch", str(fd)],
            pass_fds=(fd,),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        client.close()
        try:
            yield channel, child, log
        except BaseException:
            child.terminate()
            raise
        finally:
            channel.close()
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def _set_timeout(channel, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise socket.timeout()
    channel.settimeout(remaining)


def _dispatch(channel, path, deadline):
    token = os.urandom(_TOKEN_BYTES)
    _set_timeout(channel, deadline)
    channel.sendall(token + os.fsencode(path))
    _set_timeout(channel, deadline)
    packet = channel.recv(_LIMIT)
    if not packet.startswith(token) or len(packet) == _LIMIT:
        raise ValueError("Missing or mismatched Vulkan worker reply")
    result = json.loads(packet[_TOKEN_BYTES:])
    if not isinstance(result, dict) or result.get("status") not in (
        "executed",
        "unavailable",
        "driver-rejected",
        "timeout",
        "runtime-error",
    ):
        raise ValueError("Invalid Vulkan worker result")
    if result["status"] == "executed" and (
        result.get("runtime") != "vulkan-lavapipe"
        or not isinstance(result.get("device"), str)
        or not result["device"]
    ):
        raise ValueError("Missing Vulkan worker identity")
    return result


def _failure(channel, child, log, error):
    # EOF can precede the interpreter writing its final traceback.
    channel.close()
    try:
        child.wait(timeout=1)
    except subprocess.TimeoutExpired:
        child.terminate()
    log.seek(max(0, os.fstat(log.fileno()).st_size - 3000))
    process = CommandResult(
        tuple(child.args),
        "rejected",
        child.poll(),
        f"{error}\n{log.read().decode(errors='replace')}",
    )
    return {"status": "worker-error", "process": process.to_json()}


def execute(jobs, env, timeout):
    """Check every reply under an independent deadline. Never retry a failed dispatch."""
    outcomes = []
    remaining = iter(jobs)
    while len(outcomes) < len(jobs):
        deadline = time.monotonic() + timeout
        with _worker(env) as (channel, child, log):
            for path in remaining:
                receipt = Path(path).with_suffix(".result.json")
                receipt.unlink(missing_ok=True)
                try:
                    result = _dispatch(channel, path, deadline)
                except socket.timeout:
                    child.terminate()
                    outcomes.append({"status": "timeout"})
                    break
                except (OSError, ValueError) as error:
                    outcomes.append(_failure(channel, child, log, error))
                    break
                receipt.write_text(json.dumps(result, indent=2) + "\n")
                outcomes.append(result)
                if result["status"] == "timeout":
                    break
                deadline = time.monotonic() + timeout
    return outcomes


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as _channel:
        _serve(_channel)
