"""The test worker must stop on failures, never replaying an earlier readback."""

import os
import subprocess
import sys
from contextlib import closing

import pytest

from tests.coverage import webgl_worker


@pytest.fixture
def worker(monkeypatch, tmp_path):
    # Use real stdin/stdout pipes even without Playwright or Chromium installed.
    script = tmp_path / "exchange.py"
    script.write_text("""import json, os, sys
if sys.argv[1] == "fail":
    sys.exit(3)
if sys.argv[1] == "blocked":
    sys.stdin.read()
for i, line in enumerate(sys.stdin, 1):
    value = json.loads(line)
    serial = 1 if value == "stale" else i
    print(json.dumps(None if value == "invalid" else [serial, [os.getpid(), value]]), flush=True)
""")
    monkeypatch.setattr(webgl_worker, "_SCRIPT", script)
    children = []
    spawn = subprocess.Popen

    def capture(*args, **kwargs):
        child = spawn(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(webgl_worker.subprocess, "Popen", capture)
    yield children
    for child in children:
        assert child.poll() is not None
        assert child.stdin.closed and child.stdout.closed


def _call(pages, data, mode="ok", env=None, timeout=5):
    return pages(
        [sys.executable, "webgl.mjs", mode, "chrome"],
        data,
        env or os.environ,
        timeout=timeout,
    )


def test_shared_browser_keeps_each_response_and_closes_on_a_test_error(worker):
    with pytest.raises(ArithmeticError), closing(webgl_worker.BrowserPages()) as pages:
        one = _call(pages, "1")
        two = _call(pages, "2")
        assert [one, two] == [[worker[0].pid, 1], [worker[0].pid, 2]]
        assert len(worker) == 1
        _call(pages, "1", env=dict(os.environ, DISPLAY="other"))
        assert worker[0].poll() == 0 and len(worker) == 2
        raise ArithmeticError


@pytest.mark.parametrize(
    ("mode", "value", "error"),
    [
        ("fail", "0", RuntimeError),
        ("ok", '"stale"', RuntimeError),
        ("ok", '"invalid"', RuntimeError),
        ("blocked", "0", subprocess.TimeoutExpired),
    ],
)
def test_failed_batches_cannot_supply_a_later_result(worker, mode, value, error):
    with closing(webgl_worker.BrowserPages()) as pages:
        if mode == "ok":
            assert _call(pages, "7")[1] == 7
        # More than a pipe can hold, to exercise a blocked write.
        if mode == "blocked":
            value *= 2**20
        with pytest.raises(error):
            _call(pages, value, mode=mode, timeout=0.2 if mode == "blocked" else 5)
        assert pages.process is None and worker[0].poll() is not None
        assert _call(pages, "4") == [worker[1].pid, 4]


def test_missing_executable_leaves_the_next_batch_usable(worker, tmp_path):
    with closing(webgl_worker.BrowserPages()) as pages:
        with pytest.raises(FileNotFoundError):
            pages(
                [str(tmp_path / "missing"), "webgl.mjs", "ok", "chrome"],
                "1",
                os.environ,
                timeout=5,
            )
        assert pages.process is None and not worker
        assert _call(pages, "5") == [worker[0].pid, 5]
