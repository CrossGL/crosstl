"""WGSL functions that take a pointer to storage or workgroup memory, for the WGSL importer.

A pointer to a function or private variable becomes an ``inout`` parameter: nothing else can see the variable during
the call. Storage and workgroup memory is shared, so copying it in and out would lose the writes of other invocations,
and an atomic or a runtime-sized array cannot be copied at all. WGSL only lets such a pointer name part of a
module-scope variable (W3C WGSL, section 11.4), so a call is written to a copy of the function that names that memory
itself. Each index of the pointer that is not a literal becomes a ``uint`` parameter: ``f(&bins[i])`` calls
``f(uint(i))``, whose body reads ``bins[p_index]``.
"""

from __future__ import annotations

import re

from . import WgslAst as A
from .wgsl_expressions import Symbol
from .wgsl_types import Pointer, WgslImportError

__all__ = ["PointerParameterMixin"]

_SHARED_SPACES = ("storage", "workgroup")
_LITERAL_INDEX = re.compile(r"\d+u?")


def _split_indices(text):
    """``text`` cut at its outermost ``[index]``: the parts around them and the indices."""
    parts, indices, depth, start = [], [], 0, 0
    for position, character in enumerate(text):
        if character == "[":
            if depth == 0:
                parts.append(text[start:position])
                start = position + 1
            depth += 1
        elif character == "]":
            depth -= 1
            if depth == 0:
                indices.append(text[start:position])
                start = position + 1
    parts.append(text[start:])
    return parts, indices


def _declared_locals(node, names):
    if isinstance(node, list):
        for item in node:
            _declared_locals(item, names)
    elif hasattr(node, "__dataclass_fields__"):
        if isinstance(node, A.Local):
            names.add(node.name)
        for field in node.__dataclass_fields__:
            _declared_locals(getattr(node, field), names)
    return names


class PointerParameterMixin:
    """The converter's calls of functions with pointer parameters."""

    def takes_shared_pointer(self, function) -> bool:
        return any(
            self._is_shared_pointer(self.ctx.resolve(param.type))
            for param in function.params
        )

    @staticmethod
    def _is_shared_pointer(type_):
        return isinstance(type_, Pointer) and type_.space in _SHARED_SPACES

    def emit_user_call(self, node):
        function = self.ctx.functions[node.callee.name]
        args, memory = [], {}
        for arg, param in zip(node.args, function.params):
            type_ = self.ctx.resolve(param.type)
            if self._is_shared_pointer(type_):
                memory[param.name], indices = self._memory(function, param, arg)
                args += indices
            elif isinstance(type_, Pointer):
                args.append(self.reference_text(arg))
            else:
                args.append(self.emit_value(arg, type_))
        name = (
            self._function_on(function, memory) if memory else self.name(function.name)
        )
        return f"{name}({', '.join(args)})"

    def _memory(self, function, param, arg):
        """The memory ``arg`` points to, as the function's copy names it: its text and index parameters; and the
        values of those parameters."""
        parts, indices = _split_indices(self.reference_text(arg))
        root = parts[0].split(".")[0]
        if root in {self.name(n) for n in _declared_locals(function.body, set())}:
            raise WgslImportError(
                f"'{function.name}' takes a pointer to '{root}', which one of its variables hides",
                arg.line,
            )
        text, parameters, values = parts[0], [], []
        for index, part in zip(indices, parts[1:]):
            if not _LITERAL_INDEX.fullmatch(index):
                key = (function.name, param.name, len(parameters))
                if key not in self.pointer_indices:
                    self.pointer_indices[key] = self.fresh(f"{param.name}_index")
                name = self.pointer_indices[key]
                parameters.append(name)
                values.append(f"uint({index})")
                index = name
            text += f"[{index}]{part}"
        return (text, tuple(parameters)), values

    def _function_on(self, function, memory):
        """The name of the copy of ``function`` whose pointer parameters are ``memory``, written on first use."""
        key = (function.name, tuple(memory.items()))
        if key not in self.pointer_functions:
            first = all(
                name != function.name for name, _memory in self.pointer_functions
            )
            name = self.name(function.name)
            self.pointer_functions[key] = name if first else self.fresh(name)
            state = self.scopes, self.function, self.pending, self.current_statement
            self.pending = self.current_statement = None
            lines = self._function(function, self.pointer_functions[key], memory)
            self.scopes, self.function, self.pending, self.current_statement = state
            self.function_lines += lines
        return self.pointer_functions[key]

    def pointer_parameter(self, param, type_, memory):
        """The declarations of a pointer parameter and the symbol its name stands for."""
        if param.name in memory:
            text, indices = memory[param.name]
            return [f"uint {name}" for name in indices], Symbol(
                "alias", type_, text, space=type_.space
            )
        name = self.name(param.name)
        return [f"inout {self.declarator(type_.elem, name, param.line)}"], Symbol(
            "param", type_, name, space=type_.space
        )
