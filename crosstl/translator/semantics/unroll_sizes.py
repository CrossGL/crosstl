"""Leave out the hints to unroll loops whose copies would make a shader several times larger.

``#pragma clang loop unroll(full)`` and ``#pragma unroll`` leave the decision to the compiler of the target. HLSL's
``[unroll]`` leaves none: DXC writes out every copy before the driver sees the program. MLX asks for it on each of the
nested loops that load, multiply and store a tile, which made the DXIL of its matrix product five times larger and
its compilation ten times slower, and Direct3D's software device took minutes to compile what it returned.

A loop keeps its hint while its copies stay small, as those of a loop over the three components of a vector do, and an
array that such a loop indexes can still live in registers. The driver may unroll the others itself, as it does
for GLSL and WGSL, which have no spelling for the hint. Programs written in HLSL, Slang or CrossGL keep all of theirs.
"""

from __future__ import annotations

from .. import ast as A
from ..immutable_storage import program_functions
from ..loop_controls import LOOP_TURNS, loop_control, turn_count
from .written_stage_inputs import INTRINSIC_OUTPUT_ARGUMENTS

__all__ = ["limit_unrolling"]

# The nodes of the syntax tree that all copies of a loop may have together.
MOST_NODES = 256
_TARGETS = frozenset({"directx", "slang"})
_OWN_HINTS = frozenset({"cgl", "crossgl", "directx", "hlsl", "slang"})
_LOOPS = (A.ForNode, A.WhileNode, A.DoWhileNode)
_NOT_COUNTED = (A.TypeNode, A.AttributeNode)
_REFERENCES = (A.PointerType, A.ReferenceType)
_WRITES = frozenset({"++", "--", "&"})
_CONSTANT = frozenset({"const", "constant"})


def limit_unrolling(program, source, target) -> None:
    """Drop ``@unroll`` from the loops of ``program`` whose copies are too large for ``target``'s ``[unroll]``.

    The other loops with a hint get the number of their turns, which the generators ask for.
    """
    if target not in _TARGETS:
        return
    sizes = _Sizes(program, str(source or "").lower() not in _OWN_HINTS)
    for name in sizes.functions:
        sizes.of_function(name)


class _Sizes:
    """The number of nodes that a function, or a loop with the copies it keeps, brings into its caller."""

    def __init__(self, program, limited):
        from ..codegen.array_utils import (
            collect_literal_int_constants,
            evaluate_literal_int_expression,
        )

        constants = collect_literal_int_constants(getattr(program, "constants", None))
        for variable in getattr(program, "global_variables", None) or []:
            if _CONSTANT.intersection(getattr(variable, "qualifiers", None) or []):
                value = evaluate_literal_int_expression(
                    variable.initial_value, constants
                )
                if value is not None:
                    constants[variable.name] = value
        self.functions = program_functions(program)
        self.sizes = {}
        self.limited = limited
        self.number = lambda node: evaluate_literal_int_expression(node, constants)

    def of_function(self, name):
        if name not in self.sizes:
            self.sizes[name] = 0  # What a recursive call adds.
            self.sizes[name] = max(self.of(f.body) for f in self.functions[name])
        return self.sizes[name]

    def of(self, root):
        size = 0
        pending = list(root) if isinstance(root, list) else [root]
        while pending:
            node = pending.pop()
            if not isinstance(node, A.ASTNode) or isinstance(node, _NOT_COUNTED):
                continue
            if isinstance(node, _LOOPS):
                size += self.of_loop(node)
                continue
            size += 1
            if isinstance(node, A.FunctionCallNode):
                name = getattr(node.function, "name", node.function)
                if name in self.functions:
                    size += self.of_function(name)
            pending.extend(node.child_nodes())
        return size

    def of_loop(self, loop):
        once = 1 + sum(self.of(child) for child in loop.child_nodes())
        control = loop_control(loop)
        if control is None or control[0] != "unroll":
            return once
        turns = turn_count(loop, self.number, self.may_write)
        if turns is not None and (not self.limited or turns * once <= MOST_NODES):
            loop.annotations[LOOP_TURNS] = turns
            return turns * once
        if not self.limited:
            return once  # The generator may know a constant that this pass does not.
        loop.attributes = [
            attribute
            for attribute in loop.attributes
            if str(getattr(attribute, "name", "")).lower() != "unroll"
        ]
        return once

    def may_write(self, node, name):
        """Whether the statement or expression ``node`` itself may change the variable ``name``."""
        if isinstance(node, A.AssignmentNode):
            return getattr(node.target, "name", None) == name
        if isinstance(node, A.UnaryOpNode):
            return (
                str(node.operator).replace("post", "") in _WRITES
                and getattr(node.operand, "name", None) == name
            )
        if not isinstance(node, A.FunctionCallNode):
            return False
        places = [
            index
            for index, argument in enumerate(node.arguments or [])
            if getattr(argument, "name", None) == name
        ]
        return bool(places) and any(
            self.writes_argument(getattr(node.function, "name", node.function), index)
            for index in places
        )

    def writes_argument(self, function, index):
        if function not in self.functions:
            called = str(function).lower()
            return index in INTRINSIC_OUTPUT_ARGUMENTS.get(function, ()) or (
                called.startswith(("atomic", "interlocked"))
            )
        for definition in self.functions[function]:
            parameters = getattr(definition, "parameters", None) or []
            if index >= len(parameters):
                return True
            parameter = parameters[index]
            qualifiers = {str(q).lower() for q in parameter.qualifiers or []}
            if qualifiers & {"out", "inout"} or isinstance(
                parameter.param_type, _REFERENCES
            ):
                return True
        return False
