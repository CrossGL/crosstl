"""Run a native runtime in a process of its own, so that a driver call that never returns meets a deadline.

A thread that waits inside a graphics driver cannot be stopped: the call ignores Python signals, and closing the
context from another thread blocks as well. :class:`IsolatedComputeRuntime` therefore sends each operation of a runtime
(availability, one dispatch, a sequence of dispatches) to a Python process that it keeps for the next one. When the
deadline passes, it ends the process with everything the driver holds, and raises :class:`RuntimeAdapterDispatchError`
with ``reasonKind`` ``operation-timeout``. A driver that crashes ends only that process, and is reported as
``worker-exited``. The operation after either gets a new process.

The error names the target, the runtime, the operation, and the artifact and entry point of every dispatch. Its
``stack`` is the Python stack of the worker at the deadline, which tells whether setup, a dispatch or a readback was
waiting. It also holds the execution plan with inputs and bindings, the adapter's steps, and the prepared dispatch.
"""

from __future__ import annotations

import copyreg
import dataclasses
import faulthandler
import io
import os
import pickle
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import weakref
from functools import partial
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Callable, TypeVar

from .runtime_verification import (
    RuntimeAdapterDispatchError,
    RuntimeExecutorAvailability,
    RuntimeVerificationError,
)

__all__ = [
    "DEFAULT_TIMEOUT_SECONDS",
    "IsolatedComputeRuntime",
    "isolated_default_runtime",
]

DEFAULT_TIMEOUT_SECONDS = 120.0
# More time for a runtime that has a worker with a deadline and a report of its own, so that this report comes first.
_NESTED_SECONDS = 30.0
# Time for the worker to write its stack after the deadline, before it is ended.
_TRACE_SECONDS = 5.0
# Time for the process to start and to import what it needs.
_START_SECONDS = 120.0
_MAX_DIAGNOSTIC_BYTES = 65536
_WORKER = "from crosstl.project.isolated_runtime import serve; serve()"


class _Pickler(pickle.Pickler):
    """Pickles the read-only mappings of a request too."""

    dispatch_table = {
        **copyreg.dispatch_table,
        MappingProxyType: lambda mapping: (MappingProxyType, (dict(mapping),)),
    }


def _pickled(value: Any) -> bytes:
    payload = io.BytesIO()
    _Pickler(payload, protocol=pickle.HIGHEST_PROTOCOL).dump(value)
    return payload.getvalue()


class IsolatedComputeRuntime:
    """A native runtime whose driver calls run in a process of their own, for at most ``timeout_seconds`` each.

    ``runtime`` is the runtime to run, for instance ``OpenGLComputeRuntime()``. It is sent to the process with
    :mod:`pickle`, so it and what it was built from must be importable there.
    """

    def __init__(
        self, runtime: Any, *, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    ):
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not 0 < timeout_seconds < float("inf")
        ):
            raise ValueError("Runtime timeout must be positive and finite.")
        self.runtime = runtime
        self.timeout_seconds = timeout_seconds
        self._worker = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return getattr(self.runtime, "name", type(self.runtime).__name__)

    @property
    def supports_input_observations(self) -> bool:
        return bool(getattr(self.runtime, "supports_input_observations", False))

    def is_available(self, adapter: Any, request: Any) -> RuntimeExecutorAvailability:
        probe = getattr(self.runtime, "is_available", None)
        if not callable(probe):
            return RuntimeExecutorAvailability(True, details={"runtime": self.name})
        return self._run("is_available", adapter, None, request)

    def load_artifact(self, adapter: Any, state: Any, module_path: Path) -> Any:
        """Read the artifact in this process: no driver takes part."""
        load = getattr(self.runtime, "load_artifact", None)
        return load(adapter, state, module_path) if callable(load) else module_path

    def dispatch(self, adapter: Any, state: Any, request: Any) -> Any:
        return self._run("dispatch", adapter, state, request)

    def dispatch_sequence(self, adapter: Any, state: Any, requests: Any) -> Any:
        return self._run("dispatch_sequence", adapter, state, tuple(requests))

    def _details(self, operation: str, adapter: Any, argument: Any) -> dict[str, Any]:
        requests = argument if isinstance(argument, tuple) else (argument,)
        dispatches = [
            {
                "artifactPath": str(request.artifact_path),
                "modulePath": str(request.module_path),
                "entryPoint": request.entry_point,
            }
            for request in requests
            if operation != "is_available"
        ]
        return {
            "target": getattr(adapter, "target", None),
            "runtime": self.name,
            "operation": operation,
            "timeoutSeconds": self.timeout_seconds,
            **({"dispatches": dispatches} if dispatches else {}),
        }

    def _run(self, operation: str, adapter: Any, state: Any, argument: Any) -> Any:
        details = self._details(operation, adapter, argument)
        identity = SimpleNamespace(
            name=getattr(adapter, "name", None), target=getattr(adapter, "target", None)
        )
        message = {
            "runtime": self.runtime,
            "operation": operation,
            "adapter": identity,
            "state": _portable_state(state),
            "argument": argument,
        }
        try:
            request = _pickled(message)
        except (pickle.PicklingError, TypeError, AttributeError) as exc:
            raise RuntimeAdapterDispatchError(
                f"The runtime cannot be sent to a process of its own: {exc}",
                details={**details, "reasonKind": "runtime-not-transferable"},
            ) from exc
        try:
            with self._lock:
                answer = self._exchange(request, details)
        except RuntimeAdapterDispatchError as error:
            error.details.update(_records(state))
            raise
        _keep_records(state, answer["state"])
        if answer["error"] is not None:
            raise _raised(answer["error"], {**details, **_records(state)})
        return answer["result"]

    def _exchange(self, request: bytes, details: dict[str, Any]) -> dict[str, Any]:
        """The answer of the worker to ``request``. A worker that gives none is ended."""
        try:
            if self._worker is not None and not self._worker.is_current():
                try:
                    self.close()
                except (OSError, subprocess.SubprocessError) as exc:
                    raise _WorkerFailure(
                        "worker-cleanup-failed",
                        {"cleanupError": f"{type(exc).__name__}: {exc}"},
                    ) from exc
            if self._worker is None:
                self._worker = _Worker()
            return self._worker.exchange(request, self.timeout_seconds)
        except _WorkerFailure as failure:
            try:
                self.close()
            except (OSError, subprocess.SubprocessError) as exc:
                # Retain the reason and stack of the operation that failed, even
                # when the worker's directory or a process handle is still busy.
                failure.details["cleanupError"] = f"{type(exc).__name__}: {exc}"
            message = {
                "operation-timeout": (
                    f"The {self.name} runtime did not finish {details['operation']} within "
                    f"{self.timeout_seconds:g} seconds."
                ),
                "worker-cleanup-failed": (
                    f"Could not retire the previous {self.name} runtime process."
                ),
                "worker-exited": (
                    f"The process of the {self.name} runtime ended during {details['operation']}."
                ),
                "runtime-not-transferable": (
                    f"The {self.name} runtime or its result cannot be sent between "
                    "processes."
                ),
            }[failure.reason]
            raise RuntimeAdapterDispatchError(
                message,
                details={**details, "reasonKind": failure.reason, **failure.details},
            ) from None
        except BaseException:
            # An interrupted wait leaves an operation behind whose answer nobody expects any more.
            self.close()
            raise

    def close(self) -> None:
        """End the process. The next operation starts another one."""
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.close()

    def __getstate__(self):
        return {"runtime": self.runtime, "timeout_seconds": self.timeout_seconds}

    def __setstate__(self, state):
        self.__init__(state["runtime"], timeout_seconds=state["timeout_seconds"])


class _WorkerFailure(Exception):
    def __init__(self, reason: str, details: dict[str, Any]):
        super().__init__(reason)
        self.reason, self.details = reason, details


_T = TypeVar("_T")


def _worker_file(operation: Callable[[], _T]) -> _T:
    """Allow Windows to release a busy worker file, without replaying a dispatch."""
    for delay in (0.01, 0.03, 0.09):
        try:
            return operation()
        except OSError as exc:
            # Access denied, sharing violation, lock violation, directory not empty.
            if getattr(exc, "winerror", None) not in (5, 32, 33, 145):
                raise
            time.sleep(delay)
    return operation()


def _read_diagnostic(path: Path, start: int | None) -> str:
    """Keep the timeout marker at the head of the stack and the tail of this operation's log."""
    with path.open("rb") as stream:
        if start is not None:
            end = stream.seek(0, io.SEEK_END)
            stream.seek(max(start, end - _MAX_DIAGNOSTIC_BYTES))
        return stream.read(_MAX_DIAGNOSTIC_BYTES).decode(errors="replace")


class _Worker:
    """One process that runs :func:`serve`. Requests and answers are files, and a line on a pipe announces each."""

    def __init__(self):
        self._surroundings = _surroundings()
        self._directory = tempfile.TemporaryDirectory(
            prefix="crosstl-isolated-runtime-"
        )
        self.directory = Path(self._directory.name)
        options = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if sys.platform == "win32"
            else {"start_new_session": True}
        )
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(self._surroundings[1])
        with (self.directory / "output").open("wb") as output:
            self.process = subprocess.Popen(
                [sys.executable, "-c", _WORKER, str(self.directory)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=output,
                env=environment,
                **options,
            )
        self._started, self._output_start = False, 0
        self._lines: queue.SimpleQueue[bytes] = queue.SimpleQueue()
        threading.Thread(
            target=_read_lines, args=(self.process.stdout, self._lines), daemon=True
        ).start()
        # Also ends the process when the runtime is dropped, or this process exits.
        self.close = weakref.finalize(self, _end, self.process, self._directory)

    def is_current(self) -> bool:
        """Whether the process still runs, with the environment and the import path of this one."""
        return self.process.poll() is None and self._surroundings == _surroundings()

    def exchange(self, request: bytes, timeout_seconds: float) -> dict[str, Any]:
        """Send a request and wait for its answer. The time that the process takes to start does not count."""
        if not self._started:
            self._line(_START_SECONDS)
            self._started = True
        self._output_start = (self.directory / "output").stat().st_size
        (self.directory / "request").write_bytes(request)
        try:
            self.process.stdin.write(f"{timeout_seconds}\n".encode())
            self.process.stdin.flush()
        except OSError:
            pass  # The process has ended, and so has its pipe.
        self._line(timeout_seconds + _TRACE_SECONDS)
        # The worker wrote this file into a directory that only its own user can change.
        answer = pickle.loads((self.directory / "answer").read_bytes())
        if answer["untransferable"] is not None:
            details = {"stack": answer["untransferable"]["stack"]}
            raise _WorkerFailure("runtime-not-transferable", details)
        return answer

    def _line(self, timeout_seconds: float) -> None:
        """Wait for the next line of the process."""
        try:
            line = self._lines.get(timeout=timeout_seconds)
        except queue.Empty:
            raise _WorkerFailure("operation-timeout", self._diagnostics()) from None
        if line:
            return
        diagnostics = self._diagnostics()
        # The worker ends itself once it has written its stack at the deadline.
        if diagnostics["stack"].startswith("Timeout ("):
            raise _WorkerFailure("operation-timeout", diagnostics)
        if sys.platform != "win32":
            # Look at the end of the process without giving its number free: its children still have to be ended.
            if hasattr(os, "waitid"):
                os.waitid(os.P_PID, self.process.pid, os.WEXITED | os.WNOWAIT)
            else:  # macOS before Python 3.13
                self.process.wait()
            _end_group(self.process)
        raise _WorkerFailure(
            "worker-exited", {"returnCode": self.process.wait(), **diagnostics}
        )

    def _diagnostics(self) -> dict[str, str]:
        result = {}
        for name, start in (("stack", None), ("output", self._output_start)):
            path = self.directory / name
            result[name] = ""
            try:
                result[name] = _worker_file(partial(_read_diagnostic, path, start))
            except FileNotFoundError:
                pass
            except OSError as exc:
                # A busy output log must not mask a timeout recorded in the stack.
                result[f"{name}Error"] = f"{type(exc).__name__}: {exc}"
        return result


def _surroundings() -> tuple[dict[str, str], list[str]]:
    return dict(os.environ), [entry or os.getcwd() for entry in sys.path]


def _read_lines(stream: Any, lines: queue.SimpleQueue) -> None:
    """Pass on each line of ``stream``, and an empty one at its end."""
    with stream:
        for line in stream:
            lines.put(line)
    lines.put(b"")


def isolated_default_runtime(
    target: str, timeout_seconds: float | None = None
) -> IsolatedComputeRuntime:
    """The runtime that runs artifacts of ``target`` when the caller names none."""
    from .cuda_hip_runtime import CudaComputeRuntime, HipComputeRuntime
    from .native_runtime_drivers import (
        DirectXComputeRuntime,
        OpenGLComputeRuntime,
        VulkanComputeRuntime,
    )
    from .webgpu_runtime import WebGPUComputeRuntime

    timeout = DEFAULT_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    if target == "directx":
        runtime = DirectXComputeRuntime(worker_timeout_seconds=timeout)
        return IsolatedComputeRuntime(
            runtime, timeout_seconds=timeout + _NESTED_SECONDS
        )
    runtimes = {
        "opengl": OpenGLComputeRuntime,
        "vulkan": VulkanComputeRuntime,
        "wgsl": WebGPUComputeRuntime,
        "cuda": CudaComputeRuntime,
        "hip": HipComputeRuntime,
    }
    return IsolatedComputeRuntime(runtimes[target](), timeout_seconds=timeout)


def _portable_state(state: Any) -> Any:
    """A copy of ``state`` without the temporary directories, which belong to this process, and with no records."""
    if not dataclasses.is_dataclass(state):
        return SimpleNamespace(
            request=getattr(state, "request", None), details={}, adapter_steps=[]
        )
    return dataclasses.replace(
        state, temporary_directories=[], adapter_steps=[], details={}
    )


def _keep_records(state: Any, records: dict[str, Any]) -> None:
    details = getattr(state, "details", None)
    if isinstance(details, dict):
        details.update(records["details"])
    steps = getattr(state, "adapter_steps", None)
    if isinstance(steps, list):
        steps.extend(records["steps"])


def _end_group(process: subprocess.Popen) -> None:
    """End a process that nobody has waited for yet, and the processes it started."""
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                check=False,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            # Even when the process tree utility fails, reap our own worker.
            process.kill()
            process.wait()
            raise
        process.kill()
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # macOS refuses the signal, instead of ignoring it, when every process of the group has ended.
        pass


def _end(process: subprocess.Popen, directory: tempfile.TemporaryDirectory) -> None:
    """End a worker, and remove its files."""
    try:
        if process.returncode is None:
            _end_group(process)
            process.wait()
    finally:
        try:
            process.stdin.close()
        except OSError:
            pass
        _worker_file(directory.cleanup)


def _records(state: Any) -> dict[str, Any]:
    """What the adapter prepared for a dispatch that failed: inputs, bindings and the steps so far."""
    if state is None:
        return {}
    return {
        "runtimeExecution": state.plan.to_json(),
        "adapterSteps": [step.to_json() for step in state.adapter_steps],
        **state.details,
    }


def _raised(error: dict[str, Any], details: dict[str, Any]) -> Exception:
    """The exception that the runtime raised in its process."""
    exception = error["exception"]
    if exception is not None:
        return exception
    return RuntimeAdapterDispatchError(
        f"Native runtime {details['operation']} failed: {error['message']}",
        details={
            **details,
            "reasonKind": "runtime-failed",
            "errorType": error["type"],
            "stack": error["stack"],
        },
    )


def _described(exception: BaseException) -> dict[str, Any]:
    own = isinstance(exception, RuntimeVerificationError)
    return {
        "exception": exception if own else None,
        "type": type(exception).__name__,
        "message": str(exception),
        "stack": "".join(traceback.format_exception(exception)),
    }


def _answer(request: bytes) -> bytes:
    """Run an operation, and describe what came of it."""
    answer = {"state": None, "result": None, "error": None, "untransferable": None}
    try:
        # The caller wrote this file into a directory that only its own user can change.
        message = pickle.loads(request)
    except Exception as exception:
        return pickle.dumps({**answer, "untransferable": _described(exception)})
    state = message["state"]
    try:
        call = getattr(message["runtime"], message["operation"])
        leading = (state,) if message["operation"] != "is_available" else ()
        answer["result"] = call(message["adapter"], *leading, message["argument"])
    except Exception as exception:
        answer["error"] = _described(exception)
    answer["state"] = {"details": state.details, "steps": state.adapter_steps}
    try:
        return _pickled(answer)
    except Exception as exception:
        failure = {**_described(exception), "exception": None}
        return pickle.dumps(
            {
                **answer,
                "state": None,
                "result": None,
                "error": None,
                "untransferable": failure,
            }
        )


def serve() -> None:
    """The program of the worker: answer the requests in a directory until the caller closes the pipe."""
    directory = Path(sys.argv[1])
    # A driver may print. Only this function writes to the pipe.
    announcements = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    announcements.write(b"started\n")
    for line in sys.stdin.buffer:
        with (directory / "stack").open("w") as stack:
            faulthandler.enable(stack)
            # At the deadline, write the stack and leave, also when the caller is gone.
            faulthandler.dump_traceback_later(float(line), exit=True, file=stack)
            answer = _answer((directory / "request").read_bytes())
            faulthandler.cancel_dump_traceback_later()
            faulthandler.disable()
        (directory / "answer").write_bytes(answer)
        announcements.write(b"answered\n")
