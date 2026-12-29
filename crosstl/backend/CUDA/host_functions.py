"""The functions of a CUDA or HIP program that only the host runs.

A single-source unit holds the kernels and the host code that starts them. Only host code can contain a launch,
``kernel<<<grid, block>>>(arguments)``, so a function that contains one, and a function that calls it, runs on the
host. The importers write such a function with the ``@host_function`` attribute: CrossGL keeps it to read, and the
shared pass :mod:`crosstl.translator.semantics.host_functions` leaves it out of every shader. Its types
(``cudaStream_t``) and what only it calls have no meaning on a device and made the targets refuse the whole program;
where they wrote it, it returned success without starting the kernel.
"""

from __future__ import annotations

import re

from ..common_ast import FunctionNode

__all__ = ["HOST_FUNCTION_ATTRIBUTE", "host_functions", "launched_names"]

HOST_FUNCTION_ATTRIBUTE = "@host_function"
_DEVICE_QUALIFIERS = frozenset({"__device__", "__global__"})
_PROGRAM_LISTS = ("functions", "kernels", "statements")
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")


def _walk(node):
    """Every object and string below ``node``."""
    pending, seen = [node], set()
    while pending:
        current = pending.pop()
        if isinstance(current, str):
            yield current
        elif isinstance(current, (list, tuple, set, frozenset)):
            pending.extend(current)
        elif isinstance(current, dict):
            pending.extend(current.values())
        elif hasattr(current, "__dict__") and id(current) not in seen:
            seen.add(id(current))
            yield current
            pending.extend(vars(current).values())


def _launches(function):
    return [
        item
        for item in _walk(getattr(function, "body", None))
        if type(item).__name__ == "KernelLaunchNode"
    ]


def _calls(function):
    return {
        item.name
        for item in _walk(getattr(function, "body", None))
        if type(item).__name__ == "FunctionCallNode" and isinstance(item.name, str)
    }


def host_functions(program):
    """The functions of ``program`` that launch a kernel or call one that does, by the id of their node."""
    functions = [
        item
        for attribute in _PROGRAM_LISTS
        for item in getattr(program, attribute, None) or []
        if isinstance(item, FunctionNode)
        and type(item).__name__ != "KernelNode"
        and not _DEVICE_QUALIFIERS
        & {str(word) for word in getattr(item, "qualifiers", None) or []}
    ]
    found = {
        id(item): item
        for item in functions
        if getattr(item, "runs_on_host", False) or _launches(item)
    }
    size = 0
    while found and size != len(found):
        size = len(found)
        names = {item.name for item in found.values()}
        for item in functions:
            if id(item) not in found and _calls(item) & names:
                found[id(item)] = item
    for item in found.values():
        # The functions it calls, which show this, can be left out before the next question.
        item.runs_on_host = True
    return found


def launched_names(functions):
    """The names that the launches in ``functions`` give their kernels, template arguments included."""
    return {
        name
        for function in functions
        for launch in _launches(function)
        for text in _walk([launch.kernel_name])
        if isinstance(text, str)
        for name in _IDENTIFIER.findall(text)
    }
