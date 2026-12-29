"""Kernels that always stop the device, including unsupported template instances.

A CUDA or HIP library may specialize an entry to a diagnostic print and a trap on
one architecture. A target without a device trap cannot implement that entry.
Name it before trying to lower the string pointers and the rest of the library.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.stage_utils import collect_stage_entry_records
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import call_name, iter_functions

_TARGETS = frozenset({"directx", "opengl", "vulkan", "slang", "metal", "wgsl"})


class DeviceTrapUnsupportedError(TranslationDiagnostic):
    """A compute entry whose first action, optionally after a print, is a device trap."""

    def __init__(self, target, kernel, call):
        self.source_location = getattr(call, "source_location", None)
        self.missing_capabilities = (f"{target}.device-trap",)
        self.kernel = kernel
        super().__init__(
            f"kernel '{kernel}' unconditionally calls __trap(), which {target} cannot express",
            target=target,
            code=f"{CODE_PREFIX}{target}-device-trap-unsupported",
        )


def _trap(entry, functions):
    """Follow only unambiguous, straight-line calls. A branch or earlier return ends the proof."""
    seen = set()
    function = entry
    while function is not None and id(function) not in seen:
        seen.add(id(function))
        parameters = {param.name for param in function.parameters or ()}
        for statement in getattr(function.body, "statements", None) or ():
            if not isinstance(statement, A.ExpressionStatementNode):
                return None
            call = statement.expression
            if not isinstance(call, A.FunctionCallNode):
                return None
            name = call_name(call)
            if not name or name in parameters:
                return None
            if name == "__trap" and not call.arguments:
                return call
            if name == "printf" and name not in functions:
                continue
            function = functions.get(name)
            if function is None or len(function.parameters or ()) != len(
                call.arguments or ()
            ):
                return None
            break
        else:
            return None
    return None


def refuse_device_traps(program, report, entry_point):
    if report.source not in {"cuda", "hip"} or report.target not in _TARGETS:
        return
    functions = {}
    for function in iter_functions(program):
        name = function.name
        if name == "__trap":
            return
        # A call to an overloaded name needs the full overload resolver.
        functions[name] = None if name in functions else function
    if isinstance(entry_point, str):
        entry_point = [entry_point]
    selected = {name.strip() for name in entry_point or ()}
    for _, _, entry in collect_stage_entry_records(program, "compute", {"compute"}):
        if selected and entry.name not in selected:
            continue
        call = _trap(entry, functions)
        if call is not None:
            raise DeviceTrapUnsupportedError(report.target, entry.name, call)
