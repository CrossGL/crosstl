"""Functions that take a whole array of structured buffers, for GLSL, which has no buffer parameters.

A GLSL buffer is a block with a name of its own, and no parameter can stand for one. The GLSL generator writes a
function that takes a single buffer once per buffer, but it wrote the array ``RWStructuredBuffer<float3> b[2]`` as
unsized array parameters ``b_0`` and ``b_1`` that no GLSL compiler accepts.

:func:`bind_buffer_array_parameters` writes such a function once per declared array that a call passes: the parameter
goes and the body names the array itself. An argument that is not a declared array of buffers is refused.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .array_parameters import _declared_names
from .declaration_scopes import ScopedRenamer
from .rewrite import child_slots, clone, get_child
from .structured_layouts import _is_buffer_array

__all__ = ["BufferArrayArgumentError", "bind_buffer_array_parameters"]

_TARGETS = frozenset({"opengl", "glsl", "webgl", "gles", "essl"})


class BufferArrayArgumentError(TranslationDiagnostic):
    """An array of buffers that GLSL output cannot name in the function it is passed to."""

    def __init__(self, function, detail, target):
        super().__init__(
            f"the array of structured buffers passed to {function} {detail}",
            target=target,
            code=f"{CODE_PREFIX}buffer-array-argument",
        )


def _array_positions(function):
    return tuple(
        index
        for index, parameter in enumerate(function.parameters or [])
        if _is_buffer_array("param_type", parameter.param_type)
    )


def _calls(function):
    """The calls in ``function`` by callee name."""
    stack = [function.body]
    while stack:
        node = stack.pop()
        if isinstance(node, A.FunctionCallNode) and isinstance(
            node.function, A.IdentifierNode
        ):
            yield node
        if isinstance(node, A.ASTNode):
            stack.extend(
                get_child(node, field, key) for field, key in child_slots(node)
            )


class _Binder:
    def __init__(self, program, target):
        self.target = target
        self.taken = _declared_names(program)
        stages = getattr(program, "stages", None) or {}
        self.stages = list(stages.values() if isinstance(stages, dict) else stages)
        self.containers = [program.functions] + [
            stage.local_functions
            for stage in self.stages
            if getattr(stage, "local_functions", None)
        ]
        self.arrays = {
            variable.name
            for scope in [getattr(program, "global_variables", None)] + [
                getattr(stage, "local_variables", None) for stage in self.stages
            ]
            for variable in scope or []
            if _is_buffer_array("var_type", getattr(variable, "var_type", None))
        }
        self.generic = {}
        for container in self.containers:
            for function in container:
                if _array_positions(function):
                    self.generic.setdefault(function.name, []).append(
                        (function, container)
                    )
        self.bound = {}

    def run(self):
        if not self.generic:
            return 0
        pending = [
            function
            for container in self.containers
            for function in container
            if not _array_positions(function)
        ]
        pending += [
            stage.entry_point
            for stage in self.stages
            if getattr(stage, "entry_point", None) is not None
        ]
        while pending:
            for call in list(_calls(pending.pop())):
                if call.function.name in self.generic:
                    pending.extend(self.bind(call))
        for functions in self.generic.values():
            for function, container in functions:
                container.remove(function)
        return len(self.bound)

    def bind(self, call):
        """Make ``call`` name the functions written for its arrays; returns those that are new."""
        name = call.function.name
        overloads = [
            entry
            for entry in self.generic[name]
            if len(entry[0].parameters) == len(call.arguments)
        ]
        positions = {_array_positions(function) for function, _container in overloads}
        if len(positions) != 1:
            raise BufferArrayArgumentError(
                name,
                "meets overloads that take arrays at different positions",
                self.target,
            )
        positions = positions.pop()
        arrays = []
        for position in positions:
            argument = call.arguments[position]
            if (
                not isinstance(argument, A.IdentifierNode)
                or argument.name not in self.arrays
            ):
                raise BufferArrayArgumentError(
                    name,
                    "is not a declared array, and GLSL has no buffer parameters",
                    self.target,
                )
            arrays.append(argument.name)
        new = []
        key = (name, len(call.arguments), tuple(arrays))
        if key not in self.bound:
            self.bound[key] = self.fresh("_".join([name, *arrays]))
            for function, container in overloads:
                copy = self.written_for(function, positions, arrays, self.bound[key])
                container.insert(container.index(function), copy)
                new.append(copy)
        call.function.name = self.bound[key]
        call.arguments[:] = [
            argument
            for index, argument in enumerate(call.arguments)
            if index not in positions
        ]
        return new

    def fresh(self, name):
        stem, index = name, 1
        while name in self.taken:
            index += 1
            name = f"{stem}_{index}"
        self.taken.add(name)
        return name

    def written_for(self, function, positions, arrays, name):
        copy = clone(function)
        copy.name = name
        names = {copy.parameters[p].name: a for p, a in zip(positions, arrays)}
        copy.parameters = [
            parameter
            for index, parameter in enumerate(copy.parameters)
            if index not in positions
        ]
        used = set(arrays)
        for parameter in copy.parameters:
            if parameter.name in used:
                renamed = self.fresh(f"{parameter.name}_value")
                names[parameter.name] = parameter.name = renamed
        if isinstance(copy.body, A.BlockNode):
            renamer = ScopedRenamer(self.taken, lambda node: node.name in used)
            renamer.statements(copy.body.statements or [], names)
        return copy


def bind_buffer_array_parameters(program, target) -> int:
    """Write each function that takes a whole array of buffers once per array, in place; returns how many."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    return _Binder(program, target).run()
