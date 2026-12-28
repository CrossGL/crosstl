"""Native runtimes run in a process of their own with a deadline, so that no driver can block the caller (issue #1938)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import types
from unittest.mock import Mock

import pytest

from crosstl._crosstl import _load_project_runtime_executors
from crosstl.project import (
    DirectXComputeRuntime,
    IsolatedComputeRuntime,
    WebGPURuntimeParityAdapter,
    isolated_runtime,
    native_runtime_parity_adapter,
)
from crosstl.project.runtime_verification import (
    RuntimeAdapterDispatchError,
    RuntimeAdapterSetupError,
    RuntimeExecutorAvailability,
)
from tests.test_translator.test_webgpu_native_runtime import _verify

OUTPUT = {"b": {"values": [9.5, 11.5, 13.5], "dtype": "float32", "shape": [3]}}


class _Runtime:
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


@pytest.fixture(scope="module")
def isolated(tmp_path_factory):
    """One isolated runtime for all tests, so that the process starts once per failure."""
    runtime = _Runtime(tmp_path_factory.mktemp("isolated") / "phase")
    runtime.phase_file.write_text("")
    isolated = IsolatedComputeRuntime(runtime)
    yield isolated
    isolated.close()


def _run(isolated, tmp_path, action="", timeout=120):
    isolated.runtime.phase_file.write_text(action)
    isolated.timeout_seconds = timeout
    return _verify(tmp_path, WebGPURuntimeParityAdapter(isolated))


def test_a_runtime_gives_its_outputs_and_records(isolated, tmp_path):
    result = _run(isolated, tmp_path)
    assert result["status"] == "passed", result
    details = result["executor"]["details"]
    assert details["process"] not in (None, os.getpid())
    assert "test-dispatch" in str(result)
    # The process stays for the next operation.
    again = isolated.is_available(WebGPURuntimeParityAdapter(), None)
    assert again.details["process"] == details["process"]


@pytest.mark.parametrize("phase", ("setup", "execution", "readback"))
def test_a_blocked_operation_meets_its_deadline(isolated, tmp_path, phase):
    started = time.monotonic()
    result = _run(isolated, tmp_path, f"{phase} waits", timeout=1)
    assert time.monotonic() - started < 50
    assert result["status"] == "runtime-failed", result
    details = result["executor"].get("details")
    assert details and details["reasonKind"] == "operation-timeout", result
    assert details["target"] == "wgsl"
    assert details["runtime"] == "test-runtime"
    assert details["operation"] == "dispatch"
    assert details["timeoutSeconds"] == 1
    [dispatch] = details["dispatches"]
    assert dispatch["entryPoint"] == "compute_main"
    assert dispatch["artifactPath"].endswith("run.wgsl")
    # The stack tells which phase was waiting.
    assert f" in {phase}\n" in details["stack"]
    # The report keeps the inputs, the bindings and the dispatch under test.
    assert details["nativeRuntimeDispatch"]["modulePath"] == dispatch["modulePath"]
    [snapshot] = [
        buffer["uploadSnapshot"]
        for buffer in details["nativeRuntimeDispatch"]["buffers"].values()
        if buffer["name"] == "a"
    ]
    assert snapshot["sizeBytes"] == 12 and snapshot["sha256"]
    assert len(details["runtimeExecution"]["resourceBindings"]) == 3
    assert "bind" in [step["phase"] for step in details["adapterSteps"]]


def test_a_blocked_availability_check_is_no_missing_runtime(isolated, tmp_path):
    result = _run(isolated, tmp_path, "availability waits", timeout=1)
    assert result["status"] == "runtime-failed", result
    details = result["executor"].get("details")
    assert details and details["reasonKind"] == "operation-timeout", result
    assert details["operation"] == "is_available"
    assert " in availability\n" in details["stack"]


def test_a_crash_ends_only_the_process_of_the_runtime(isolated, tmp_path):
    result = _run(isolated, tmp_path, "execution exits")
    assert result["status"] == "runtime-failed", result
    details = result["executor"]["details"]
    assert details["reasonKind"] == "worker-exited"
    assert details["returnCode"] == 7
    assert "the driver is lost" in details["output"]
    (tmp_path / "next").mkdir()
    assert _run(isolated, tmp_path / "next")["status"] == "passed"


@pytest.mark.parametrize(
    "action,expected", [("refuses", "queue"), ("fails", "ZeroDivisionError")]
)
def test_errors_of_the_runtime_reach_the_caller(isolated, tmp_path, action, expected):
    result = _run(isolated, tmp_path, f"setup {action}")
    assert result["status"] == "runtime-failed", result
    assert expected in str(result["executor"]["details"])


def test_worker_failure_survives_cleanup_error(isolated, tmp_path, monkeypatch):
    end = isolated_runtime._end

    def cleanup(*args):
        end(*args)
        raise PermissionError("directory is busy")

    with monkeypatch.context() as patch:
        patch.setattr(isolated_runtime, "_end", cleanup)
        result = _run(isolated, tmp_path, "readback opens")
    details = result["executor"]["details"]
    assert details.get("reasonKind") == "runtime-not-transferable", result
    assert "generator" in details["stack"]
    assert details["cleanupError"] == "PermissionError: directory is busy"
    retry = tmp_path / "retry"
    retry.mkdir()
    assert _run(isolated, retry)["status"] == "passed"


def _busy_file():
    error = PermissionError("directory is busy")
    error.winerror = 32  # ERROR_SHARING_VIOLATION
    return error


def test_replacing_a_worker_retries_a_busy_directory(isolated, tmp_path, monkeypatch):
    isolated.runtime.phase_file.write_text("")
    isolated.timeout_seconds = 120
    previous = isolated.is_available(WebGPURuntimeParityAdapter(), None)
    directory = isolated._worker._directory
    original = directory.cleanup
    attempts = 0

    def busy_once():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _busy_file()
        original()

    with monkeypatch.context() as patch:
        patch.setattr(directory, "cleanup", busy_once)
        patch.setenv("CROSSTL_TEST_RESTART", "1")
        result = _run(isolated, tmp_path)
    assert result["status"] == "passed", result
    assert result["executor"]["details"]["process"] != previous.details["process"]
    assert attempts == 2


def test_an_unreadable_worker_log_preserves_the_timeout(tmp_path, monkeypatch):
    worker = object.__new__(isolated_runtime._Worker)
    worker.directory = tmp_path
    worker._output_start = 0
    worker._lines = Mock()
    worker._lines.get.return_value = b""
    (tmp_path / "stack").write_bytes(b"Timeout (0:00:01)!\n  in dispatch\n")
    (tmp_path / "output").write_bytes(b"diagnostic text")
    original = isolated_runtime._read_diagnostic
    attempts = []

    def locked(path, start):
        attempts.append(path.name)
        if path.name == "stack" and attempts.count("stack") == 1:
            raise _busy_file()
        if path.name == "output":
            raise PermissionError("cannot read output")
        return original(path, start)

    with monkeypatch.context() as patch:
        patch.setattr(isolated_runtime, "_read_diagnostic", locked)
        with pytest.raises(isolated_runtime._WorkerFailure) as caught:
            worker._line(1)
    assert caught.value.reason == "operation-timeout"
    assert " in dispatch" in caught.value.details["stack"]
    assert "cannot read output" in caught.value.details["outputError"]
    assert attempts.count("output") == 1


def test_diagnostics_keep_timeout_header_and_only_this_operations_output(tmp_path):
    worker = object.__new__(isolated_runtime._Worker)
    worker.directory = tmp_path
    limit = isolated_runtime._MAX_DIAGNOSTIC_BYTES
    stack = b"Timeout (0:00:01)!\n  in setup\n" + b"X" * limit
    (tmp_path / "stack").write_bytes(stack)
    output = b"previous" + b"Y" * limit + b"latest"
    (tmp_path / "output").write_bytes(output)
    worker._output_start = len(b"previous")
    details = worker._diagnostics()
    assert details["stack"] == stack[:limit].decode()
    assert details["output"] == output[-limit:].decode()
    worker._output_start = len(output) - len(b"latest")
    assert worker._diagnostics()["output"] == "latest"


def test_permanently_busy_worker_directory_reports_the_operation(isolated, tmp_path):
    stale = Mock()
    stale.is_current.return_value = False
    process = Mock(returncode=0)
    directory = Mock()
    directory.cleanup.side_effect = _busy_file()
    stale.close.side_effect = lambda: isolated_runtime._end(process, directory)
    isolated.close()
    isolated._worker = stale
    result = _run(isolated, tmp_path)
    assert result["status"] == "runtime-failed"
    details = result["executor"].get("details")
    assert details and details["reasonKind"] == "worker-cleanup-failed", result
    assert details["operation"] == "is_available"
    assert "directory is busy" in details["cleanupError"]
    assert isolated._worker is None
    assert directory.cleanup.call_count == 4


def test_windows_reaps_worker_when_taskkill_times_out(monkeypatch):
    process = Mock(pid=1234, returncode=None)
    directory = Mock()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        patch.setattr(
            subprocess,
            "run",
            Mock(side_effect=subprocess.TimeoutExpired("taskkill", 15)),
        )
        with pytest.raises(subprocess.TimeoutExpired):
            isolated_runtime._end(process, directory)
    process.kill.assert_called_once_with()
    process.wait.assert_called_once_with()
    process.stdin.close.assert_called_once_with()
    directory.cleanup.assert_called_once_with()


def test_what_cannot_be_sent_is_refused(isolated, tmp_path, monkeypatch):
    result = _run(isolated, tmp_path, "readback opens")
    details = result["executor"]["details"]
    assert details.get("reasonKind") == "runtime-not-transferable", result

    module = types.ModuleType("only_in_this_process")
    module.Runtime = type("Runtime", (), {"__module__": module.__name__})
    module.Runtime.is_available = lambda *arguments: True
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for runtime in (_Runtime(lambda: None), module.Runtime()):
        isolated = IsolatedComputeRuntime(runtime)
        with pytest.raises(
            RuntimeAdapterDispatchError, match="cannot be sent"
        ) as error:
            isolated.is_available(WebGPURuntimeParityAdapter(), None)
        isolated.close()
        assert error.value.details["reasonKind"] == "runtime-not-transferable"


@pytest.mark.skipif(sys.platform == "win32", reason="uses the number of a process")
def test_the_processes_of_a_driver_end_with_it(isolated, tmp_path):
    result = _run(isolated, tmp_path, "execution starts", timeout=5)
    details = result["executor"].get("details")
    assert details and details["reasonKind"] == "operation-timeout", result
    child = int(details["output"].split()[-1])
    for _ in range(100):
        # A process that has ended but still has an entry is a zombie.
        status = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(child)], capture_output=True, text=True
        ).stdout.strip()
        if not status or status.startswith("Z"):
            break
        time.sleep(0.1)
    assert not status or status.startswith("Z")


@pytest.mark.parametrize("timeout", (0, -1, float("inf"), float("nan"), True, "2"))
def test_a_deadline_is_positive_and_finite(timeout):
    with pytest.raises(ValueError, match="positive and finite"):
        IsolatedComputeRuntime(None, timeout_seconds=timeout)


def test_default_runtimes_are_isolated():
    for target in ("directx", "opengl", "vulkan", "webgpu", "cuda", "hip"):
        runtime = native_runtime_parity_adapter(target).runtime
        assert isinstance(runtime, IsolatedComputeRuntime)
        assert runtime.timeout_seconds >= 120
    assert (
        native_runtime_parity_adapter(
            "opengl", timeout_seconds=5
        ).runtime.timeout_seconds
        == 5
    )
    directx = native_runtime_parity_adapter("directx", timeout_seconds=5).runtime
    # Direct3D has a worker of its own for buffer views, whose report comes first.
    assert directx.runtime.worker_timeout_seconds == 5 < directx.timeout_seconds
    metal = native_runtime_parity_adapter("metal", timeout_seconds=5).runtime
    assert metal.timeout_seconds == 5
    with pytest.raises(ValueError, match="IsolatedComputeRuntime"):
        native_runtime_parity_adapter(
            "directx", DirectXComputeRuntime(), timeout_seconds=5
        )


def test_the_command_line_sets_the_deadline_of_built_in_runtimes():
    executors = _load_project_runtime_executors(
        (),
        native_adapter_specs=(
            "opengl",
            f"webgpu={__name__}:OUTPUT",
        ),
        native_timeout_seconds=7.5,
    )
    assert executors["opengl"].runtime.timeout_seconds == 7.5
    assert executors["wgsl"].runtime is OUTPUT
