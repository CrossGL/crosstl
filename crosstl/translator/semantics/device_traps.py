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

    def __init__(self, target, kernel, call, *, other_entry=None):
        self.source_location = getattr(call, "source_location", None)
        self.missing_capabilities = (f"{target}.device-trap",)
        self.kernel = kernel
        self.other_entry = other_entry
        reason = f"kernel '{kernel}' unconditionally calls __trap(), which {target} cannot express"
        if other_entry is not None:
            reason += f". To translate one entry independently, try entry_point={other_entry!r}"
        else:
            reason += ". Choose a source configuration or specialization that avoids this trap"
        super().__init__(
            reason,
            target=target,
            code=f"{CODE_PREFIX}{target}-device-trap-unsupported",
        )


def _calls(function):
    for statement in getattr(function.body, "statements", None) or ():
        if not isinstance(statement, A.ExpressionStatementNode):
            return
        call = statement.expression
        if not isinstance(call, A.FunctionCallNode):
            return
        yield call_name(call), call.arguments, call


def _parameter_names(function):
    return tuple(param.name for param in function.parameters or ())


def _trap(entry, functions, calls, parameter_names):
    """Follow only unambiguous, straight-line calls. A branch or earlier return ends the proof."""
    seen = set()
    function = entry
    while function is not None and id(function) not in seen:
        seen.add(id(function))
        parameters = parameter_names(function)
        for name, arguments, call in calls(function):
            if not name or name in parameters:
                return None
            if name == "__trap" and not arguments:
                return call
            if name == "printf" and name not in functions:
                continue
            function = functions.get(name)
            if function is None or len(parameter_names(function)) != len(
                arguments or ()
            ):
                return None
            break
        else:
            return None
    return None


def refuse_trapping_kernels(target, declarations, entries, calls, parameter_names):
    """Apply the same proof to specialized CUDA/HIP functions and their CrossGL forms."""
    if target not in _TARGETS:
        return
    functions = {}
    for function in declarations:
        name = function.name
        if name == "__trap":
            return
        # A call to an overloaded name needs the full overload resolver.
        functions[name] = None if name in functions else function
    # Keep the first refusal, even when another kernel can be selected by
    # name. An example selector does not guarantee the other entry compiles.
    first, other = None, None
    for entry in entries:
        call = _trap(entry, functions, calls, parameter_names)
        if call is not None:
            if first is None:
                first = entry.name, call
        elif other is None and functions.get(entry.name) is entry:
            other = entry.name
        if first is not None and other is not None:
            break
    if first is not None:
        raise DeviceTrapUnsupportedError(target, *first, other_entry=other)


def refuse_device_traps(program, report, entry_point):
    if report.source not in {"cuda", "hip"} or report.target not in _TARGETS:
        return
    if isinstance(entry_point, str):
        entry_point = [entry_point]
    selected = {name.strip() for name in entry_point or ()}
    entries = (
        entry
        for _, _, entry in collect_stage_entry_records(program, "compute", {"compute"})
        if not selected or entry.name in selected
    )
    refuse_trapping_kernels(
        report.target, iter_functions(program), entries, _calls, _parameter_names
    )
