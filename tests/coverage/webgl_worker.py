"""Test-only Chromium process with a new isolated Playwright page per draw batch."""

import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import suppress
from pathlib import Path

_SCRIPT = Path(__file__).with_name("webgl_pages.mjs")


class BrowserPages:
    def __init__(self):
        self.process = None

    def close(self, *, failed=False):
        child, self.process = self.process, None
        if child is None:
            return
        if failed:
            child.kill()
        with child:
            with suppress(BrokenPipeError):
                child.stdin.close()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                raise
            if child.returncode and not failed:
                raise RuntimeError("WebGL page worker failed at shutdown")

    def __call__(self, command, body, env, *, timeout):
        deadline = time.monotonic() + timeout
        node, _, package, chrome = command
        env = env.copy()
        env.pop("PYTEST_CURRENT_TEST", None)
        if self.process and (command, env) != self.config:
            self.close()
        if self.process is None:
            self.process = subprocess.Popen(
                [node, str(_SCRIPT), package, chrome],
                text=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                env=env,
            )
            self.config = command, env
            self.serial = 0
        self.serial += 1
        # Bound the write as well as the response. A dead worker cannot
        # silently substitute a previous draw, or a later test's result.
        with ThreadPoolExecutor(max_workers=1) as thread:
            try:
                return thread.submit(self._request, self.process, body).result(
                    timeout=max(0, deadline - time.monotonic())
                )
            except FutureTimeout as exc:
                self.close(failed=True)
                raise subprocess.TimeoutExpired(command, timeout) from exc
            except BaseException:
                self.close(failed=True)
                raise

    def _request(self, child, body):
        try:
            child.stdin.write(body + "\n")
            child.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError(
                "WebGL page worker stopped before reading a batch"
            ) from exc
        line = child.stdout.readline()
        if not line:
            raise RuntimeError("WebGL page worker stopped without a readback")
        response = json.loads(line)
        if not isinstance(response, list) or len(response) != 2:
            raise RuntimeError("Incomplete WebGL batch")
        serial, data = response
        if type(serial) is not int or serial != self.serial:
            raise RuntimeError("Unexpected WebGL batch number")
        return data
