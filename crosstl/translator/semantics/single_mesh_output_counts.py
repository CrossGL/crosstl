"""One ``SetMeshOutputCounts`` call for the mesh shaders that call it once on each path.

GLSL and SPIR-V let a mesh shader set its counts in several places, as long as an invocation reaches one of them::

    if (culled) { SetMeshOutputsEXT(0, 0); return; }
    uint n = count();
    SetMeshOutputsEXT(n, n / 3);

DXC's validator accepts one call that every write of the outputs follows, and slangc writes the same call.
:func:`join_mesh_output_counts` computes the counts of each path first::

    bool sets_counts = culled;
    uint n = 0;
    if (!sets_counts) { n = count(); }
    uint vertex_count = sets_counts ? 0 : n;
    uint primitive_count = sets_counts ? 0 : n / 3;
    GroupMemoryBarrier();
    SetMeshOutputCounts(vertex_count, primitive_count);
    if (sets_counts) { return; }

GL_EXT_mesh_shader asks for the call to be in uniform control flow, so the condition has one value for the workgroup.
What a path runs before its call stays under that path's condition; only its declarations move out. The fence keeps
DXC from writing the call into both branches again: its optimizer copies no block that holds a barrier. A second call with
the same constant counts is dropped. A call in a loop or a ``switch``, or a path whose locals share a name, keeps its
form, and the generator refuses it.
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import clone, is_pure
from .stage_varyings import FreshNames, stage_name, stages

__all__ = ["join_mesh_output_counts"]

_TARGETS = frozenset({"directx", "slang"})
_BOOL = A.PrimitiveType("bool")
_ZEROS = {"int": 0, "uint": 0, "float": 0.0, "bool": False}


class _NoSingleCall(Exception):
    """The calls have no place that every path shares."""


def join_mesh_output_counts(program, target) -> int:
    """Give each mesh entry of ``program`` one call that sets its counts; returns how many entries changed."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    changed = 0
    for stage in stages(program):
        entry = getattr(stage, "entry_point", None)
        if stage_name(stage) != "mesh" or not isinstance(entry.body, A.BlockNode):
            continue
        if sum(_is_call(node) for node in entry.body.walk()) < 2:
            continue
        try:
            paths = _Paths(program, entry)
            before, counts, after = paths.split(
                [clone(statement) for statement in entry.body.statements]
            )
        except _NoSingleCall:
            continue
        if paths.are_joined:
            counts = _stored(counts, before, paths.fresh)
            fence = A.FunctionCallNode(A.IdentifierNode("memoryBarrierShared"), [])
            before.append(A.ExpressionStatementNode(fence))
        call = A.MeshOpNode("SetMeshOutputCounts", counts)
        entry.body.statements = [*before, A.ExpressionStatementNode(call), *after]
        changed += 1
    return changed


def _stored(counts, statements, fresh):
    """``counts`` as the names of locals that ``statements`` declare last."""
    names = [fresh(name) for name in ("vertex_count", "primitive_count")]
    for name, count in zip(names, counts):
        statements.append(A.VariableNode(name, A.PrimitiveType("uint"), count))
    return [A.IdentifierNode(name) for name in names]


def _is_call(node):
    return isinstance(node, A.MeshOpNode) and node.operation == "SetMeshOutputCounts"


def _sets_counts(node):
    return node is not None and any(_is_call(item) for item in node.walk())


def _statements(node):
    if node is None:
        return []
    return list(node.statements) if isinstance(node, A.BlockNode) else [node]


def _lone_call(statement):
    call = getattr(statement, "expression", None)
    return call if _is_call(call) else None


def _leaves(statements):
    return bool(statements) and isinstance(statements[-1], A.ReturnNode)


class _Paths:
    """Splits the statements of one entry at the call that sets its counts."""

    def __init__(self, program, entry):
        self.fresh = FreshNames(program)
        self.are_joined = False
        names = [parameter.name for parameter in entry.parameters or []]
        names += [item.name for item in program.global_variables or []]
        names += [item.name for item in program.constants or []]
        names += [n.name for n in entry.body.walk() if isinstance(n, A.VariableNode)]
        self.repeated = {name for name in names if names.count(name) > 1}

    def split(self, statements):
        """``(the statements before the call, the counts, the statements behind it)``."""
        for index, statement in enumerate(statements):
            if not _sets_counts(statement):
                continue
            before, rest = statements[:index], statements[index + 1 :]
            call = _lone_call(statement)
            if call is not None:
                return before, call.arguments, self.without_repeats(call, rest)
            if isinstance(statement, A.IfNode):
                then = _statements(statement.then_branch)
                other = _statements(statement.else_branch)
                # What follows belongs to the path that reaches it.
                if _leaves(then):
                    other, rest = self.followed_by(other, rest), []
                elif _leaves(other):
                    then, rest = self.followed_by(then, rest), []
                return self.join(before, statement.condition, then, other, rest)
            break
        raise _NoSingleCall

    def followed_by(self, branch, rest):
        for statement in branch:
            if getattr(statement, "name", None) in self.repeated:
                raise _NoSingleCall  # It may hide a variable that ``rest`` reads.
        return [*branch, *rest]

    @staticmethod
    def without_repeats(call, statements):
        """``statements`` without the calls that set the constant counts of ``call`` again."""
        kept = []
        for statement in statements:
            again = _lone_call(statement)
            if again is None:
                if _sets_counts(statement):
                    raise _NoSingleCall
                kept.append(statement)
            elif not _same_constants(call.arguments, again.arguments):
                raise _NoSingleCall
        return kept

    def join(self, before, condition, then, other, rest):
        if any(_sets_counts(statement) for statement in rest):
            raise _NoSingleCall
        self.are_joined = True
        name = self.fresh("sets_counts")
        chosen = A.IdentifierNode(name)
        then_before, then_counts, then_after = self.split(then)
        other_before, other_counts, other_after = self.split(other)
        before = [
            *before,
            A.VariableNode(name, _BOOL, condition),
            *self.moved(then_before, chosen),
            *self.moved(other_before, A.UnaryOpNode("!", clone(chosen))),
        ]
        counts = [
            _chosen(chosen, first, second)
            for first, second in zip(then_counts, other_counts)
        ]
        after = []
        if _leaves(then_after) and not rest:
            after = other_after
            other_after = []
        if then_after or other_after:
            after.insert(
                0,
                A.IfNode(
                    clone(chosen),
                    A.BlockNode(then_after),
                    A.BlockNode(other_after) if other_after else None,
                ),
            )
        return before, counts, [*after, *rest]

    def moved(self, statements, condition):
        """``statements`` of one path in the block around it: its declarations, and the rest under ``condition``."""
        declared, guarded = [], []
        for statement in statements:
            if any(isinstance(node, A.ReturnNode) for node in statement.walk()):
                raise _NoSingleCall
            if not isinstance(statement, A.VariableNode):
                guarded.append(statement)
                continue
            value = statement.initial_value
            if statement.name in self.repeated:
                raise _NoSingleCall
            if value is None or _is_constant(value):
                declared.append(statement)
                continue
            zero = _ZEROS.get(getattr(statement.var_type, "name", None))
            declared.append(
                A.VariableNode(
                    statement.name,
                    statement.var_type,
                    (
                        None
                        if zero is None
                        else A.LiteralNode(zero, clone(statement.var_type))
                    ),
                )
            )
            guarded.append(
                A.ExpressionStatementNode(
                    A.AssignmentNode(A.IdentifierNode(statement.name), value)
                )
            )
        if guarded:
            declared.append(A.IfNode(clone(condition), A.BlockNode(guarded), None))
        return declared


def _is_constant(node):
    return isinstance(node, A.LiteralNode)


def _same_constants(first, second):
    return all(
        _is_constant(left) and _is_constant(right) and left.value == right.value
        for left, right in zip(first, second)
    )


def _is_repeatable(count):
    if isinstance(count, A.TernaryOpNode):
        parts = count.condition, count.true_expr, count.false_expr
        return all(_is_repeatable(part) for part in parts)
    return is_pure(count)


def _chosen(condition, first, second):
    if not _is_repeatable(first) or not _is_repeatable(second):
        raise _NoSingleCall
    if _same_constants([first], [second]):
        return first
    return A.TernaryOpNode(clone(condition), first, second)
