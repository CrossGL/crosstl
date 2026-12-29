"""Driver for the isolated worker tests.

Unpickling a runtime imports the module that defines its class inside the operation deadline.
Keep pytest and the test harness out of that import so the worker reaches the requested phase.
"""

import os
import subprocess
import sys
import time

from crosstl.project.runtime_verification import (
    RuntimeAdapterSetupError,
    RuntimeExecutorAvailability,
)

OUTPUT = {"b": {"values": [9.5, 11.5, 13.5], "dtype": "float32", "shape": [3]}}


class BlockingRuntime:
    """A runtime whose driver waits, fails or ends the process in one phase, which a file next to it names."""

    name = "test-runtime"

    def __init__(self, phase_file):
        self.phase_file = phase_file

    def is_available(self, adapter, request):
        self.availability()
        return RuntimeExecutorAvailability(True, details={"process": os.getpid()})

    def dispatch(self, adapter, state, request):
        assert adapter.target == "wgsl"
        assert request.buffers["a"].value == [1.0, 2.0, 3.0]
        self.setup()
        state.details["process"] = os.getpid()
        state.record_step("dispatch", "test-dispatch")
        self.execution()
        return self.readback()

    def driver(self, phase):
        action = self.phase_file.read_text().split()
        if action[:1] != [phase]:
            return None
        if action[1] == "waits":
            time.sleep(60)
        if action[1] == "exits":
            print("the driver is lost", flush=True)
            os._exit(7)
        if action[1] == "refuses":
            raise RuntimeAdapterSetupError("no queue", details={"reasonKind": "queue"})
        if action[1] == "opens":
            return (value for value in ())
        if action[1] == "starts":
            wait = [sys.executable, "-c", "import time; time.sleep(60)"]
            child = subprocess.Popen(wait)
            print(child.pid, flush=True)
            time.sleep(60)
        raise ZeroDivisionError("driver bug")

    def availability(self):
        self.driver("availability")

    def setup(self):
        self.driver("setup")

    def execution(self):
        self.driver("execution")

    def readback(self):
        return self.driver("readback") or OUTPUT
