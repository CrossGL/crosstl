"""A stalled compiler driver must not leave its workers running into the next check."""

import os
import subprocess
import sys
import time

import pytest

from tools.coverage import validators


def test_compiler_keeps_its_environment_and_separate_diagnostics(tmp_path):
    command = [
        sys.executable,
        "-I",
        "-S",
        "-c",
        "import os, sys; print('dump'); print(os.environ['VERDICT'], file=sys.stderr); "
        "open('output', 'w').close(); sys.exit(2)",
    ]
    result = validators.run(
        command, str(tmp_path), {"VERDICT": "invalid"}, stdout=False
    )
    assert (tmp_path / "output").is_file()
    assert not result.accepted and not result.timed_out and result.log == "invalid"


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX process groups")
def test_timeout_stops_only_the_compilers_process_group(monkeypatch, tmp_path):
    import fcntl

    monkeypatch.setattr(validators, "TIMEOUT", 2)
    python = [sys.executable, "-I", "-S", "-c"]
    # The driver exits early. Its worker still owns the pipes and the output file,
    # as it would if the driver had been killed while compiling a shader.
    driver = """
import fcntl, os, signal, time
if os.fork():
    os._exit(0)
signal.alarm(12)
with open("worker", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    print(os.getpgrp(), file=lock, flush=True)
    time.sleep(10)
"""
    with subprocess.Popen(
        [*python, "import sys; sys.stdin.read()"], stdin=subprocess.PIPE
    ) as unrelated:
        try:
            result = validators.run([*python, driver], str(tmp_path))
            assert result.timed_out and not result.accepted
            assert unrelated.poll() is None
            with (tmp_path / "worker").open() as lock:
                deadline = time.monotonic() + 2
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            pytest.fail("a compiler worker survived the timeout")
                        time.sleep(0.01)
                assert int(lock.read()) != os.getpgrp()
        finally:
            unrelated.stdin.close()
    assert unrelated.returncode == 0
