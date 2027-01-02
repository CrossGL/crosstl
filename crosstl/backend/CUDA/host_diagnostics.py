"""Report CPU work that cannot run in a CUDA or HIP shader import."""

from __future__ import annotations

import warnings

from ...translator.diagnostics import CODE_PREFIX, Diagnostic
from ..common_ast import FunctionCallNode, FunctionNode, SyncNode
from .host_functions import _walk


class HostRuntimeWarning(UserWarning):
    """An imported shader still needs the operations described in this diagnostic."""

    def __init__(self, diagnostic):
        self.diagnostic = diagnostic
        super().__init__(str(diagnostic))


class HostOperations:
    """Keep the operations recognized by the importer, without guessing from a name prefix."""

    def __init__(self, program, language):
        self.language = language
        self.calls = {}
        self.unsafe = False
        functions = [
            node
            for attribute in ("functions", "kernels", "statements")
            for node in getattr(program, attribute, ()) or ()
            if isinstance(node, FunctionNode) and node.body is not None
        ]
        self.has_kernel = any("__global__" in (f.qualifiers or ()) for f in functions)
        if self.has_kernel:
            for f in functions:
                if f.name == "main" and not {"__device__", "__global__"}.intersection(
                    f.qualifiers or ()
                ):
                    f.runs_on_host = True

    def record(self, function, operation):
        if function is None or not getattr(function, "runs_on_host", False):
            self.unsafe = True
        self.calls.setdefault(getattr(function, "name", "<global>"), set()).add(
            operation
        )

    def skipped_main(self, function, importer):
        # HIP deliberately skips main when a kernel is present. None of
        # these calls reaches the normal runtime or kernel launch visitors.
        for node in _walk(function.body):
            if type(node).__name__ == "KernelLaunchNode":
                self.record(function, f"{node.kernel_name}<<<...>>>")
            elif (
                isinstance(node, SyncNode) and node.sync_type == "hipDeviceSynchronize"
            ):
                self.record(function, "hipDeviceSynchronize()")
            elif (
                isinstance(node, FunctionCallNode)
                and isinstance(node.name, str)
                and node.name not in {"sizeof", "dim3", "alignof"}
                and node.name not in importer.HIP_RUNTIME_ERROR_WRAPPER_NAMES
                and not importer.is_user_defined_function(node.name)
            ):
                self.record(function, f"{node.name}()")

    def check(self, importer):
        if not self.calls:
            return
        functions = [
            f"{name} calls {', '.join(sorted(operations))}"
            for name, operations in self.calls.items()
        ]
        reason = (
            f"{self.language.upper()} host operations cannot run in a shader. "
            + ". ".join(functions)
        )
        if not self.has_kernel or self.unsafe:
            raise importer.IMPORT_REFUSAL_TYPE([reason])
        diagnostic = Diagnostic(
            "warning",
            f"{CODE_PREFIX}{self.language}-host-code",
            reason + ". Keep those calls in your host application.",
        )
        warnings.warn(HostRuntimeWarning(diagnostic), stacklevel=3)


def note_call(importer, operation):
    """Low-level code generators may be used just to describe a source file."""
    report = getattr(importer, "host_operations", None)
    if report is not None:
        report.record(getattr(importer, "current_function", None), operation)
