"""Have every invocation of the workgroup reach a barrier that stands in a branch only some of them take.

Apple GPUs let a threadgroup barrier in such a branch wait for the threads that take it, and MLX's matrix-vector
kernels rely on it::

    if (lane == 0) {
      shared[at] = sum;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sum += shared[at + 1];
    }

The other targets need every invocation to reach a barrier: SPIR-V, GLSL and HLSL leave such a program undefined, and
in WGSL it is an error (WGSL section 15.2, "Uniformity"). CUDA's ``__syncthreads()`` may hang there.
:func:`share_barriers_in_branches` closes the branch before the barrier and opens it again behind it::

    bool taken = lane == 0;
    if (taken) { shared[at] = sum; }
    workgroupBarrier();
    if (taken) { sum += shared[at + 1]; }

A loop around a barrier runs as often for every invocation, so its header must have one value in the workgroup and must
not depend on what the branch computes. The invocations outside the branch only wait. A branch stays as it is if its
condition has one value in the workgroup, if a function it calls holds the barrier, or if a statement leaves it. So do
the branches of a function that returns early and has subgroup operations in HLSL and GLSL output: the software
subgroups converge its exits together with the barriers in the branches behind them.

WGSL has no barriers of a subgroup, so there the whole workgroup waits in their place. One that orders no memory, as
``simdgroup_barrier(mem_flags::mem_none)``, has no effect that a program could see, and WGSL output leaves it out.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_input_reads import stage_entries
from .exits_before_barriers import (
    SOFTWARE_SUBGROUPS,
)
from .exits_before_barriers import TARGETS as _WITHOUT_EXITS
from .exits_before_barriers import (
    _branches,
    _expression,
    _jumps,
    _names,
    _nodes,
    _Program,
    _returns,
    _root,
    _statements,
    _Uniformity,
    _uses_subgroups,
    _written,
    workgroup_parameters,
)
from .hub_types import call_name, iter_functions
from .rewrite import clone
from .static_locals import zero_value

__all__ = ["share_barriers_in_branches"]

TARGETS = _WITHOUT_EXITS | {"cuda", "hip", "mojo"}
_CONSTANT = frozenset({"const", "constexpr", "let"})
_IDLE = "subgroupExecutionBarrier"


def share_barriers_in_branches(program, target) -> int:
    """Close and reopen the branches of ``program`` around the barriers in them; returns how many changed."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    if target == "wgsl":
        _drop_idle_barriers(program)
    kernels = [entry for entry in stage_entries(program) if entry[0] == "compute"]
    facts = _Program(program, target)
    if not kernels or not facts.synchronizing:
        return 0
    changed = 0
    for function, uniform in workgroup_parameters(facts, kernels).values():
        if (
            isinstance(function, A.FunctionNode)
            and isinstance(function.body, A.BlockNode)
            and facts.synchronizes(function.body)
            and not (
                target in SOFTWARE_SUBGROUPS
                and _returns(function.body)
                and _uses_subgroups(facts, function)
            )
        ):
            changed += _Branches(facts, function, uniform).block(function.body)
    return changed


def _drop_idle_barriers(program):
    functions = list(iter_functions(program))
    if any(function.name == _IDLE for function in functions):
        return
    for function in functions:
        for node in _nodes(function.body):
            if isinstance(node, A.BlockNode):
                node.statements = [
                    statement
                    for statement in node.statements
                    if call_name(_expression(statement)) != _IDLE
                ]


class _Unreachable(Exception):
    """A barrier that the invocations outside the branch cannot reach."""


class _Branches:
    def __init__(self, facts, function, uniform):
        self.facts, self.function, self.uniform = facts, function, uniform
        self.values = _Uniformity(facts, function, uniform)
        self.names = _names(function.body) | self.values.locals | self.values.varying
        self.names |= {parameter.name for parameter in function.parameters or []}

    def block(self, block):
        """Rewrite the statements of ``block``, outer branches first; returns how many branches changed."""
        changed, result = 0, []
        statements = _statements(block)
        for position, statement in enumerate(statements):
            made = self.opened(statement, statements, position)
            if made is None:
                for inner in _branches(statement):
                    if inner and self.facts.synchronizes(inner):
                        changed += self.block(inner)
            changed += made is not None
            result.append(statement if made is None else made)
        statements[:] = result
        return changed

    def opened(self, statement, statements, position):
        """The block in place of the branch ``statement``, or ``None`` where it stays."""
        if (
            not isinstance(statement, A.IfNode)
            or statement.else_if_bodies
            or not self.facts.synchronizes(_statements(statement.then_branch))
            or self.facts.synchronizes(_statements(statement.else_branch))
            or self.values.value(statement.condition)
        ):
            return None
        names, outside = set(self.names), self.values
        body = clone(statement.then_branch)
        # Which values the branch has in common, if every invocation takes it.
        statements[position] = body
        self.values = _Uniformity(self.facts, self.function, self.uniform)
        self.computed = _computed(body)
        try:
            taken = self.unique("taken")
            made = self.guarded(_statements(body), taken, statement.else_branch)
            flag = A.VariableNode(
                taken, A.PrimitiveType("bool"), initial_value=statement.condition
            )
            return A.BlockNode([flag, *made])
        except _Unreachable:
            self.names = names
            return None
        finally:
            statements[position], self.values = statement, outside

    def guarded(self, body, taken, otherwise=None):
        """The statements of ``body`` for the invocations that ``taken`` names, and its barriers for all."""
        declared, result, segment = [], [], []
        elsewhere = _names(_statements(otherwise))

        def close():
            nonlocal otherwise, segment
            if segment or otherwise is not None:
                condition = A.IdentifierNode(taken)
                result.append(A.IfNode(condition, A.BlockNode(segment), otherwise))
            segment, otherwise = [], None

        for item in body:
            if self.facts.synchronizes([item]):
                close()
                result += self.shared(item, taken)
            elif _returns(item) or _jumps(item):
                raise _Unreachable
            elif isinstance(item, A.VariableNode):
                segment += self.moved(item)
                declared.append(item)
            else:
                segment.append(item)
        if {item.name for item in declared} & elsewhere:
            raise _Unreachable  # The other branch means another variable of that name.
        close()
        for item in declared:
            item.initial_value = zero_value(item.var_type)
            item.qualifiers = [
                q for q in item.qualifiers or [] if str(q) not in _CONSTANT
            ]
            item.is_mutable = True
        return [*declared, *result]

    def shared(self, item, taken):
        """The statements in place of ``item``, which holds a barrier."""
        if self.facts.is_barrier(item):
            return [item]
        if isinstance(item, A.BlockNode):
            return [A.BlockNode(self.guarded(item.statements, taken))]
        if isinstance(item, A.IfNode) and not item.else_if_bodies:
            if self.facts.synchronizes(_statements(item.else_branch)):
                raise _Unreachable
            inner = self.unique("taken")
            both = A.BinaryOpNode(A.IdentifierNode(taken), "&&", item.condition)
            flag = A.VariableNode(inner, A.PrimitiveType("bool"), initial_value=both)
            otherwise = item.else_branch
            if otherwise is not None:
                otherwise = A.BlockNode(
                    [A.IfNode(A.IdentifierNode(taken), otherwise, None)]
                )
            made = self.guarded(_statements(item.then_branch), inner, otherwise)
            return [A.BlockNode([flag, *made])]
        if isinstance(item, A.ForNode) and self.counts(item):
            made = self.guarded(_statements(item.body), taken)
            item.body = A.BlockNode(made)
            return [item]
        raise _Unreachable

    def counts(self, loop):
        """Whether every invocation can run the header of ``loop`` and finds the same number of rounds."""
        counter = loop.init
        if (
            not isinstance(counter, A.VariableNode)
            or counter.name in _computed(loop.body)
            or not self.values.value(counter.initial_value)
            or not self.values.value(loop.condition)
            or counter.name not in _names(loop.condition)
        ):
            return False
        update = getattr(loop.update, "expression", loop.update)
        written = _written(update)
        step = getattr(update, "value", None)
        read = _names([counter.initial_value, loop.condition, step])
        return (
            isinstance(written, A.IdentifierNode)
            and written.name == counter.name
            and self.values.value(step)
            and not (read - {counter.name}) & self.computed
        )

    def moved(self, declaration):
        """The assignments that ``declaration`` leaves behind when its variable is declared before the branch."""
        declared, value = declaration.var_type, declaration.initial_value
        if (
            declared is None
            or getattr(declared, "name", None) == "auto"
            or isinstance(declared, (A.PointerType, A.ReferenceType, A.ArrayType))
        ):
            raise _Unreachable
        if value is None:
            return []
        place = A.IdentifierNode(declaration.name)
        return [A.ExpressionStatementNode(A.AssignmentNode(place, value))]

    def unique(self, base):
        name, count = base, 1
        while name in self.names:
            count += 1
            name = f"{base}_{count}"
        self.names.add(name)
        return name


def _computed(body):
    """The names that ``body`` declares, writes or hands to a function by reference."""
    found = set()
    for node in _nodes(body):
        if isinstance(node, A.VariableNode):
            found.add(node.name)
        elif isinstance(node, A.UnaryOpNode) and node.operator == "&":
            found.add(_root(node.operand))
        elif isinstance(node, A.FunctionCallNode):
            found.update(map(_root, node.arguments))
        else:
            found.add(_root(_written(node)))
    return found - {None}
