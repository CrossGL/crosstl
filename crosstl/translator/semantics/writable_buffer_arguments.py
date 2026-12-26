"""Writable buffers that a call passes to a read-only buffer parameter, for HLSL and Slang.

.. code-block:: glsl

    float get(StructuredBuffer<float> b, uint i) { return b[i]; }

    get(source, i) + get(result, i)

``result`` is a ``RWStructuredBuffer<float>``. CrossGL lets a function that only reads take it, as Metal's ``const``
pointers do. HLSL and Slang have no conversion between the two resource types, so the call goes to a copy of ``get``
whose parameter is a ``RWStructuredBuffer<float>``. The copies are made for the helpers that ``get`` calls too, and a
function that no call needs any more is dropped.
"""

from __future__ import annotations

from .. import ast as A
from .declaration_scopes import declared_names, read_names
from .hub_types import call_name, iter_functions
from .rewrite import clone
from .scoped_walk import ScopedWalker, parameter_type, program_stages

__all__ = ["TARGETS", "copy_readers_of_writable_buffers"]

TARGETS = frozenset({"directx", "hlsl", "slang"})

_WRITABLE = {
    "Buffer": "RWBuffer",
    "ByteAddressBuffer": "RWByteAddressBuffer",
    "StructuredBuffer": "RWStructuredBuffer",
}


def copy_readers_of_writable_buffers(program, target) -> int:
    """Give each writable buffer passed for a read-only one a function that takes it; returns the number of copies."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    helpers = _Helpers(program)
    if not helpers.functions:
        return 0
    calls = _Calls(program, helpers)
    calls.run_program()
    copies = 0
    while helpers.added:
        function, stage = helpers.added.pop()
        copies += 1
        calls.run(function, stage)
    if copies:
        helpers.drop_replaced()
    return copies


def _buffer_name(declared):
    return declared.name if isinstance(declared, A.NamedType) else None


class _Helpers:
    """The functions of ``program`` that take a read-only buffer, and their copies."""

    def __init__(self, program):
        self.program = program
        self.functions, self.copies = {}, {}
        self.added, self.replaced = [], set()
        for stage in (None, *program_stages(program)):
            for function in self._functions(stage):
                if function.body is not None and any(
                    _buffer_name(parameter_type(parameter)) in _WRITABLE
                    for parameter in function.parameters or []
                ):
                    known = self.functions.setdefault(function.name, [])
                    known.append((function, stage))
        self.taken = None

    def _functions(self, stage):
        if stage is None:
            return list(self.program.functions or [])
        return list(getattr(stage, "local_functions", None) or [])

    def reader(self, call):
        """``(function, stage)`` of the one function that ``call`` names, or ``None``."""
        found = [
            entry
            for entry in self.functions.get(call_name(call), ())
            if len(entry[0].parameters) == len(call.arguments or [])
        ]
        return found[0] if len(found) == 1 else None

    def copy(self, function, stage, indices):
        """The copy of ``function`` whose parameters at ``indices`` are writable buffers."""
        key = id(function), indices
        if key not in self.copies:
            copied = clone(function)
            copied.name = self._unique(f"{function.name}_writable")
            for index in indices:
                # A copy shares the types of the original.
                parameter = copied.parameters[index]
                declared = parameter_type(parameter)
                parameter.param_type = A.NamedType(
                    _WRITABLE[declared.name], generic_args=declared.generic_args
                )
            self._place(function, copied, stage)
            self.functions.setdefault(copied.name, []).append((copied, stage))
            self.copies[key] = copied
            self.added.append((copied, stage))
            self.replaced.add(function.name)
        return self.copies[key]

    def _place(self, function, copied, stage):
        functions = self._functions(stage)
        position = next(i for i, known in enumerate(functions) if known is function)
        functions.insert(position + 1, copied)
        self._set(stage, functions)

    def _set(self, stage, functions):
        if stage is None:
            self.program.functions = functions
        else:
            stage.local_functions = functions

    def _unique(self, base):
        if self.taken is None:
            self.taken = declared_names(self.program) | read_names(self.program)
            self.taken |= {function.name for function in iter_functions(self.program)}
        name, suffix = base, 2
        while name in self.taken:
            name, suffix = f"{base}_{suffix}", suffix + 1
        self.taken.add(name)
        return name

    def drop_replaced(self):
        """Drop the functions whose calls all name a copy now."""
        size = -1
        while size != len(self.replaced):
            size = len(self.replaced)
            called = {
                call_name(node)
                for function in iter_functions(self.program)
                if function.body is not None
                for node in function.body.walk()
                if isinstance(node, A.FunctionCallNode)
            }
            gone = self.replaced - called
            for stage in (None, *program_stages(self.program)):
                functions = self._functions(stage)
                kept = [f for f in functions if f.name not in gone]
                if len(kept) != len(functions):
                    self._set(stage, kept)
            self.replaced -= gone


class _Calls(ScopedWalker):
    """Sends the calls that pass a writable buffer for a read-only one to copies."""

    def __init__(self, program, helpers):
        super().__init__(program)
        self.helpers = helpers

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        found = self.helpers.reader(node)
        if found is None:
            return
        function, stage = found
        indices = tuple(
            index
            for index, (parameter, argument) in enumerate(
                zip(function.parameters, node.arguments)
            )
            if self._is_writable(parameter_type(parameter), argument)
        )
        if indices:
            copied = self.helpers.copy(function, stage, indices)
            node.function = A.IdentifierNode(copied.name)
            node.name = node.function

    def _is_writable(self, declared, argument):
        writable = _WRITABLE.get(_buffer_name(declared))
        given = self.scope.node_type(argument)
        return writable is not None and _buffer_name(given) == writable
