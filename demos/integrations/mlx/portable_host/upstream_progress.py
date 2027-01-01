"""Report upstream worker progress before the runner can lose the evidence directory."""

import contextlib
import json
import sys
import threading
import time


def checkpoint(path, tests):
    """Describe the recorded prefix, without interpreting results or printing diagnostics."""
    try:
        records = json.loads(path.read_text(encoding="utf-8"))["tests"]
        if not isinstance(records, list) or any(
            not isinstance(r, dict) for r in records
        ):
            return "checkpoint unavailable"
        count = len(records)
        if [r.get("test") for r in records] != list(tests[:count]):
            return "checkpoint unavailable"
    except FileNotFoundError:
        count = 0
    except (OSError, ValueError, TypeError, KeyError):
        # The worker replaces the contents after each test. Try again next minute.
        return "checkpoint unavailable"
    status = f"{count}/{len(tests)} records"
    if count < len(tests):
        status += f", awaiting {tests[count]}"
    return status


@contextlib.contextmanager
def follow(directory, tests, trace=None, *, interval=60):
    """Watch the worker's existing files without touching the bounded subprocess or its logs."""
    stop = threading.Event()
    started = time.monotonic()

    def report():
        while not stop.wait(interval):
            progress = checkpoint(directory / "upstream.json", tests)
            if trace is not None:
                with contextlib.suppress(OSError):
                    progress += f", compact trace {trace.stat().st_size} bytes"
            seconds = int(time.monotonic() - started)
            print(
                f"MLX {directory.name} worker at {seconds}s, {progress}",
                file=sys.stderr,
                flush=True,
            )

    monitor = threading.Thread(target=report, daemon=True)
    monitor.start()
    try:
        yield
    finally:
        stop.set()
        monitor.join()
