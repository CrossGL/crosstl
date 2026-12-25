"""Have every invocation of the workgroup reach a barrier that stands in a branch only some of them take.

Apple GPUs let a threadgroup barrier in such a branch wait for the threads that take it, and MLX's matrix-vector
kernels rely on it::

    if (lane == 0) {
      shared[at] = sum;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sum += shared[at + 1];
    }

The other targets need every invocation to reach a barrier: SPIR-V, GLSL and HLSL leave such a program undefined, and
in WGSL it is an error (WGSL section 15.2, "Uniformity"). CUDA's ``__syncthreads()`` may hang there. :func:`share_barriers_in_branches` closes the branch before
the barrier and opens it again behind it::

    bool taken = lane == 0;
    if (taken) { shared[at] = sum; }
    workgroupBarrier();
    if (taken) { sum += shared[at + 1]; }

The invocations outside the branch only wait. A branch stays as it is if its condition has one value in the workgroup,
if a barrier is deeper inside it than another branch of the same kind, or if a statement leaves the branch.
"""

from __future__ import annotations

from .. import ast as A
from .exits_before_barriers import TARGETS as _WITHOUT_EXITS
from .exits_before_barriers import (
    _branches,
    _jumps,
    _names,
    _Program,
    _returns,
    _statements,
    _uniform_parameters,
    _Uniformity,
)
from .hub_types import iter_functions
from .static_locals import zero_value

__all__ = ["share_barriers_in_branches"]

TARGETS = _WITHOUT_EXITS | {"cuda", "hip", "mojo"}
_CONSTANT = frozenset({"const", "constexpr", "let"})


def share_barriers_in_branches(program, target) -> int:
    """Close and reopen the branches of ``program`` around the barriers in them; returns how many changed."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    facts = _Program(program)
    changed = 0
    for function in iter_functions(program):
        if not isinstance(function.body, A.BlockNode) or not facts.synchronizes(
            function.body
        ):
            continue
        values = _Uniformity(facts, function, _uniform_parameters(function))
        changed += _Branches(facts, values, function).block(function.body)
    return changed


class _Branches:
    def __init__(self, facts, values, function):
        self.facts, self.values = facts, values
        self.names = _names(function.body) | values.locals | values.varying
        self.names |= {parameter.name for parameter in function.parameters or []}

    def block(self, block):
        """Rewrite the statements of ``block``, inner branches first; returns how many branches changed."""
        changed, result = 0, []
        statements = _statements(block)
        for statement in statements:
            for inner in _branches(statement):
                if inner and self.facts.synchronizes(inner):
                    changed += self.block(inner)
            made = self.opened(statement)
            changed += made is not None
            result += [statement] if made is None else made
        statements[:] = result
        return changed

    def opened(self, statement):
        """The statements in place of the branch ``statement``, or ``None`` where it stays."""
        if (
            not isinstance(statement, A.IfNode)
            or statement.else_if_bodies
            or self.values.value(statement.condition)
        ):
            return None
        body = _statements(statement.then_branch)
        barriers = [item for item in body if self.facts.is_barrier(item)]
        others = [item for item in body if not self.facts.is_barrier(item)]
        if (
            not self.facts.synchronizes(barriers)
            or self.facts.synchronizes([*others, *_statements(statement.else_branch)])
            or any(_returns(item) or _jumps(item) for item in body)
        ):
            return None
        taken = self.unique("taken")
        declared, segments = [], [[]]
        for item in body:
            if self.facts.is_barrier(item):
                segments += [item, []]
            elif isinstance(item, A.VariableNode):
                moved = self.moved(item)
                if moved is None:
                    return None
                declared.append(item)
                segments[-1] += moved
            else:
                segments[-1].append(item)
        if {item.name for item in declared} & _names(
            _statements(statement.else_branch)
        ):
            return None  # The other branch means another variable of that name.
        for item in declared:
            item.initial_value = zero_value(item.var_type)
            item.qualifiers = [
                q for q in item.qualifiers or [] if str(q) not in _CONSTANT
            ]
            item.is_mutable = True
        boolean = A.PrimitiveType("bool")
        result = [
            A.VariableNode(taken, boolean, initial_value=statement.condition),
            *declared,
        ]
        otherwise = statement.else_branch
        for segment in segments:
            if not isinstance(segment, list):
                result.append(segment)
            elif segment or otherwise is not None:
                condition = A.IdentifierNode(taken)
                result.append(A.IfNode(condition, A.BlockNode(segment), otherwise))
                otherwise = None
        return [A.BlockNode(result)]

    def moved(self, declaration):
        """The assignments that ``declaration`` leaves behind when its variable is declared before the branch."""
        declared, value = declaration.var_type, declaration.initial_value
        if (
            declared is None
            or getattr(declared, "name", None) == "auto"
            or isinstance(declared, (A.PointerType, A.ReferenceType, A.ArrayType))
        ):
            return None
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
