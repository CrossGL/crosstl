"""Reject implicit loss of vector components in CrossGL source.

A scalar can be splatted. Constructors can select components explicitly.
An implicit change in the width of a vector has no common meaning across
the targets. Check known types during local type inference so later
references see the same declarations even when names are shadowed.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .builtin_function_names import BUILTIN_FUNCTION_NAMES
from .declared_types import entry_dropped_function_ids
from .hub_types import call_name, iter_functions, type_from_node
from .inferred_locals import InferredLocals
from .lane_reads import type_spelling
from .scoped_walk import parameter_type


class InvalidConversionError(TranslationDiagnostic):
    """An implicit conversion would change the width of a vector."""

    code = CODE_PREFIX + "crossgl-invalid-conversion"

    def __init__(self, node, source, destination, where, target):
        self.source_location = getattr(node, "source_location", None)
        self.source_type = _type_name(source)
        self.target_type = _type_name(destination)
        self.conversion_reason = (
            "vector-to-scalar" if destination.lanes == 1 else "vector-width-mismatch"
        )
        super().__init__(
            f"cannot implicitly convert '{self.source_type}' to '{self.target_type}' {where}",
            target=target,
        )


class InvalidArgumentError(TranslationDiagnostic):
    """No overload accepts the vector shape of the supplied argument."""

    code = CODE_PREFIX + "crossgl-invalid-argument"

    def __init__(self, call, name, value, position, target):
        self.source_location = getattr(call, "source_location", None)
        self.function_name = name
        self.argument_position = position
        self.source_type = _type_name(value)
        super().__init__(
            f"no matching overload of '{name}' accepts '{self.source_type}' for argument {position}",
            target=target,
        )


def _type_name(value):
    return type_spelling(value) or (
        f"{value.kind}{value.bits}"
        if value.lanes == 1
        else f"vec{value.lanes}<{value.kind}{value.bits}>"
    )


def check_and_infer_values(program, target, entry_point):
    if isinstance(program, A.ShaderNode):
        _CheckedLocals(program, target, entry_point).run_program()


class _CheckedLocals(InferredLocals):
    def __init__(self, program, target, entry_point):
        super().__init__(program)
        self.target = target
        self.write_types = target not in ("cgl", "crossgl")
        self.skip = entry_dropped_function_ids(program, entry_point)
        self.signatures = {}
        for function in iter_functions(program):
            # A user overload can coexist with a library overload that alone
            # accepts the call, for instance a scalar dot beside vector dot.
            if function.name not in BUILTIN_FUNCTION_NAMES:
                self.signatures.setdefault(function.name, []).append(function)

    def run_program(self):
        for node in self.program.constants or []:
            if isinstance(node, A.ConstantNode):
                self._walk(node.value)
                self._conversion(
                    type_from_node(node.const_type),
                    node.value,
                    f"in constant '{node.name}'",
                )
        for node in self.program.global_variables or []:
            if isinstance(node, A.VariableNode) and id(node) not in self.skip:
                self._walk(node.initial_value)
                self.visit_declaration(node)
        super().run_program()

    def run(self, function, stage):
        if id(function) not in self.skip:
            self.function = function
            self.result = type_from_node(function.return_type)
            super().run(function, stage)

    def _conversion(self, destination, value, where):
        if destination is None or value is None:
            return
        source = self.scope.infer_certain(value)
        if source and source.lanes not in (1, destination.lanes):
            raise InvalidConversionError(value, source, destination, where, self.target)

    def visit_declaration(self, node):
        if node.initial_value is not None:
            self._conversion(
                type_from_node(node.var_type),
                node.initial_value,
                f"in initializer of '{node.name}'",
            )

    def visit(self, node):
        if isinstance(node, A.ReturnNode):
            self._conversion(
                self.result, node.value, f"in return from '{self.function.name}'"
            )
        elif isinstance(node, A.AssignmentNode) and node.operator == "=":
            self._conversion(
                self.scope.infer_certain(node.target), node.value, "in assignment"
            )
        elif isinstance(node, A.FunctionCallNode):
            self._check_arguments(node)

    def _check_arguments(self, call):
        name = call_name(call)
        overloads = self.signatures.get(name)
        if (
            not overloads
            or not call.arguments
            or self.scope.is_declared(name)
            or call.generic_args
        ):
            return
        # Only compare overloads which can take the supplied arguments. A generic
        # or an unresolved parameter may still accept the call.
        count = len(call.arguments)
        candidates = []
        for function in overloads:
            params = function.parameters or []
            if count <= len(params) and all(
                getattr(p, "default_value", None) is not None for p in params[count:]
            ):
                if function.generic_params:
                    return
                candidates.append(params)
        if not candidates:
            return
        for index, argument in enumerate(call.arguments):
            value = self.scope.infer_certain(argument)
            if value is None or value.lanes == 1:
                continue
            remaining = []
            for params in candidates:
                wanted = type_from_node(parameter_type(params[index]))
                if wanted is None or wanted.lanes == value.lanes:
                    remaining.append(params)
            if not remaining:
                raise InvalidArgumentError(call, name, value, index + 1, self.target)
            candidates = remaining
