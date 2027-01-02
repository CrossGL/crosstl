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

A branch that returns behind its barrier takes what follows it as its ``else``.

A loop around a barrier runs as often for every invocation, so its header must have one value in the workgroup and must
not depend on what the branch computes. So must the value that a ``switch`` around a barrier tests. The invocations
outside the branch only wait. A function called there that holds a barrier gets a copy for every invocation that is
told which ones took the branch, as one behind an early return does (:mod:`.exits_before_barriers`). A branch stays as
it is if its condition has one value in the workgroup or if a statement leaves it. So do the branches of a function
that returns early and has subgroup operations in HLSL and GLSL output: the software subgroups converge its exits
together with the barriers in the branches behind them.

The branches of an ``if`` with an ``else`` that holds a barrier as well follow each other, each with its own flag.

WGSL has no barriers of a subgroup, so there the whole workgroup waits in their place. One that orders no memory, as
``simdgroup_barrier(mem_flags::mem_none)``, has no effect that a program could see, and WGSL output leaves it out.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_input_reads import stage_entries
from .exits_before_barriers import (
    _LOOPS,
    ROUNDS,
    SOFTWARE_SUBGROUPS,
)
from .exits_before_barriers import TARGETS as _WITHOUT_EXITS
from .exits_before_barriers import (
    _branches,
    _declare_beside,
    _exit_names,
    _Exits,
    _expression,
    _is_shared,
    _loop_header,
    _names,
    _nodes,
    _Program,
    _returns,
    _rewrite_exits,
    _root,
    _statements,
    _Uniformity,
    _Unproven,
    _uses_subgroups,
    _written,
    drop_uncalled,
    workgroup_parameters,
)
from .hub_types import call_name, iter_functions
from .rewrite import child_values, clone
from .static_locals import zero_value
from .uneven_loop_rounds import declare_rounds, loop_in_rounds

__all__ = ["share_barriers_in_branches"]

TARGETS = _WITHOUT_EXITS | {"cuda", "hip", "mojo"}
_CONSTANT = frozenset({"const", "constexpr", "let"})
_IDLE = "subgroupExecutionBarrier"


def share_barriers_in_branches(
    program, target, everywhere=False, *, align_exits=False
) -> int:
    """Close and reopen the branches of ``program`` around the barriers in them; returns how many changed.

    ``everywhere`` does so for Metal as well, for barriers that no source program placed there.
    With ``align_exits``, also bring early returns into step on targets that require it. The count still covers
    only the branches changed.
    """
    share = isinstance(program, A.ShaderNode) and (everywhere or target in TARGETS)
    align_exits = align_exits and target in _WITHOUT_EXITS
    if not share and not align_exits:
        return 0
    if share and target == "wgsl":
        _drop_idle_barriers(program)
    kernels = [entry for entry in stage_entries(program) if entry[0] == "compute"]
    if not kernels:
        return 0
    facts = _Program(program, target)
    # A program with a name of its own for it keeps its uneven loops.
    facts.counts_rounds = target == "wgsl" and not any(
        getattr(node, "name", None) == ROUNDS for node in program.walk()
    )
    if facts.counts_rounds:
        facts.branching |= facts.looping
    functions = None
    uniformity = {} if align_exits else None
    changed = 0
    if share and not facts.initial_sync.isdisjoint(facts.branching):
        functions = workgroup_parameters(facts, kernels)
        changed = _share_branches(facts, functions, target, uniformity)
        for origin, function in facts.added:
            _declare_beside(program, origin, function)
        drop_uncalled(program, [origin for origin, _ in facts.added])
        if changed and facts.counts_rounds:
            declare_rounds(program)
    if align_exits:
        # A branch rewrite moves barriers and can introduce new calls and
        # declarations. Share the scan only when every body stayed intact.
        if changed:
            facts = _Program(program, target)
            functions = uniformity = None
        _rewrite_exits(program, target, kernels, facts, functions, uniformity)
    return changed


def _share_branches(facts, functions, target, uniformity):
    changed = 0
    for function, uniform in functions.values():
        if not isinstance(function, A.FunctionNode) or not isinstance(
            function.body, A.BlockNode
        ):
            continue
        # A branch rewrite edits statement lists in place. Consult the
        # original scan only while even shared lists are untouched.
        if changed:
            if not facts.synchronizes(function.body):
                continue
        elif (
            id(function) not in facts.branching
            or id(function) not in facts.initial_sync
        ):
            continue
        if (
            target in SOFTWARE_SUBGROUPS
            and _returns(function.body)
            and _uses_subgroups(facts, function)
        ):
            continue
        rewrite = _Branches(facts, function, uniform)
        changed += rewrite.leaving(_statements(function.body))
        changed += rewrite.block(function.body)
        # opened() restores the original analysis after trying the branch
        # with all invocations. Only unchanged bodies can use it for exits.
        if uniformity is not None and not changed and id(function) in facts.returning:
            uniformity[id(function)] = rewrite.values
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
        self.values = None
        self.names = None

    def leaving(self, statements):
        """Rewrite the branches of a function's body that run a barrier and return; returns how many changed.

        What follows such a branch is what the other invocations run, so it becomes the ``else`` of the branch.
        """
        changed = 0
        for position in reversed(range(len(statements) - 1)):
            statement = statements[position]
            if (
                not isinstance(statement, A.IfNode)
                or any(_branches(statement)[1:])
                or not self.facts.synchronizes(_statements(statement.then_branch))
            ):
                continue
            whole = clone(statement)
            body = _statements(whole.then_branch)
            if not isinstance(body[-1], A.ReturnNode) or body[-1].value is not None:
                continue
            body.pop()
            whole.else_branch = A.BlockNode(
                [clone(later) for later in statements[position + 1 :]]
            )
            made = self.opened(whole, [*statements[:position], whole], position)
            if made is not None:
                statements[position:] = [made]
                changed += 1
        return changed

    def block(self, block):
        """Rewrite the statements of ``block``, outer branches first; returns how many branches changed."""
        changed, result = 0, []
        statements = _statements(block)
        for position, statement in enumerate(statements):
            made = self.opened(statement, statements, position)
            if made is None and self.runs_unevenly(statement):
                made = self.in_step(statement, statements, position)
            if made is None:
                for inner in _lists(statement):
                    if inner and self.facts.synchronizes(inner):
                        changed += self.block(inner)
            changed += made is not None
            result.append(statement if made is None else made)
        statements[:] = result
        return changed

    def parts(self, statement):
        """``(condition, branch, other branch)`` of an ``if`` with a barrier in one of its two branches."""
        if not isinstance(statement, A.IfNode) or statement.else_if_bodies:
            return None
        condition, branch = statement.condition, statement.then_branch
        otherwise = statement.else_branch
        first, second = (
            self.facts.synchronizes(_statements(each)) for each in (branch, otherwise)
        )
        if first == second:
            return None
        if first:
            return condition, branch, otherwise
        return (
            A.UnaryOpNode("!", condition),
            otherwise,
            branch if _statements(branch) else None,
        )

    def opened(self, statement, statements, position):
        """The block in place of the branch ``statement``, or ``None`` where it stays."""
        if not isinstance(statement, A.IfNode) or not any(
            map(self.facts.synchronizes, _branches(statement))
        ):
            return None
        # Straight-line barriers need neither uniformity analysis nor new names.
        self.analyze()
        if all(
            self.values.value(condition)
            for condition in [statement.condition, *statement.else_if_conditions]
        ):
            return None
        self.name()
        parts = self.parts(statement)
        if parts is None:
            return self.chain(statement, statements, position)
        condition, branch, otherwise = parts
        names, outside, added = set(self.names), self.values, dict(self.facts.held)
        count = len(self.facts.added)
        body = clone(branch)
        # Analyze the cloned body as though every invocation takes the
        # branches with barriers. Restore its nested statement lists before
        # guarding it, including when uniformity analysis fails.
        edits = []
        try:
            statements[position] = self.entered(body, edits)
            self.values = _Uniformity(self.facts, self.function, self.uniform)
        finally:
            statements[position] = statement
            while edits:
                changed, original = edits.pop()
                changed[:] = original
        try:
            self.settle(body)
            taken = self.unique("taken")
            made = self.guarded(_statements(body), taken, otherwise)
            flag = A.VariableNode(
                taken, A.PrimitiveType("bool"), initial_value=condition
            )
            return A.BlockNode([flag, *made])
        except _Unreachable:
            self.names, self.facts.held = names, added
            del self.facts.added[count:]
            return None
        finally:
            self.values = outside

    def analyze(self):
        """Find the values that every invocation has in common, once for the function."""
        if self.values is None:
            self.values = _Uniformity(self.facts, self.function, self.uniform)

    def name(self):
        """Find the names that the function uses, once for the function."""
        if self.names is None:
            self.names = (
                _names(self.function.body) | self.values.locals | self.values.varying
            )
            self.names |= {p.name for p in self.function.parameters or []}

    def runs_unevenly(self, statement):
        """Whether ``statement`` is a loop around a barrier that WGSL refuses, as invocations may leave it early."""
        if (
            not self.facts.counts_rounds
            or not isinstance(statement, _LOOPS)
            or not self.facts.synchronizes(statement.body)
        ):
            return False
        self.analyze()
        return not self.values.even_loop(statement)

    def in_step(self, loop, statements, position):
        """The block in place of ``loop`` that every invocation runs equally often, or ``None`` where it stays."""
        self.name()
        names, outside, added = set(self.names), self.values, dict(self.facts.held)
        count = len(self.facts.added)
        whole = clone(loop)
        first = [whole.init] if getattr(whole, "init", None) is not None else []
        # Which values the body has in common, if every invocation runs it.
        statements[position] = A.BlockNode([*first, *_statements(whole.body)])
        self.values = _Uniformity(self.facts, self.function, self.uniform)
        self.computed, self.settled = set(), set()
        try:
            return A.BlockNode(self.rounds(whole, None))
        except _Unreachable:
            self.names, self.facts.held = names, added
            del self.facts.added[count:]
            return None
        finally:
            statements[position], self.values = loop, outside

    def rounds(self, loop, taken):
        """The statements that run ``loop`` in step, for the invocations that ``taken`` names or for all."""
        if (
            not self.facts.counts_rounds
            or not isinstance(loop, (A.ForNode, A.WhileNode, A.DoWhileNode))
            or self.facts.synchronizes(_loop_header(loop))
            or _returns(loop.body)
        ):
            raise _Unreachable
        whole = [*_loop_header(loop), *_statements(loop.body)]
        computed = _computed(self.facts, whole)
        counters = {
            node.init.name
            for node in _nodes(loop.body)
            if isinstance(node, A.ForNode) and isinstance(node.init, A.VariableNode)
        }
        outside = self.computed
        self.computed = outside | computed
        self.values.varying |= computed - counters
        try:
            made = loop_in_rounds(loop, taken, self.unique, self.moved, self.guarded)
            if made is None:
                raise _Unreachable
            return made
        finally:
            self.computed = outside

    def chain(self, statement, statements, position):
        """The branches of ``statement`` one after another, each for the invocations whose flag names it."""
        names, outside, added = set(self.names), self.values, dict(self.facts.held)
        count = len(self.facts.added)
        whole = clone(statement)
        statements[position] = A.BlockNode(
            [A.BlockNode(body) for body in _branches(whole)]
        )
        self.values = _Uniformity(self.facts, self.function, self.uniform)
        self.settle(statements[position])
        try:
            return A.BlockNode(self.arms(whole))
        except _Unreachable:
            self.names, self.facts.held = names, added
            del self.facts.added[count:]
            return None
        finally:
            statements[position], self.values = statement, outside

    def arms(self, statement, taken=None):
        """The branches of ``statement`` one after another, for the invocations that ``taken`` names or for all."""
        first, last, *between = _branches(statement)
        bodies = [first, *between, *([last] if last else [])]
        conditions = [statement.condition, *statement.else_if_conditions, None]
        flags, result = [], []
        for condition in conditions[: len(bodies)]:
            outside = [A.UnaryOpNode("!", A.IdentifierNode(flag)) for flag in flags]
            within = [A.IdentifierNode(taken)] if taken else []
            terms = [*within, *outside, *([condition] if condition else [])]
            both = terms[0]
            for term in terms[1:]:
                both = A.BinaryOpNode(both, "&&", term)
            flags.append(self.unique("taken"))
            result.append(
                A.VariableNode(flags[-1], A.PrimitiveType("bool"), initial_value=both)
            )
        for body, flag in zip(bodies, flags):
            result.append(A.BlockNode(self.guarded(body, flag)))
        return result

    def settle(self, body):
        """Find what ``body`` computes, and its variables that every invocation can compute as well.

        ``int kind = n + 1;`` is one of these if ``n`` has one value in the workgroup and ``body`` writes neither. The
        parameters of an inlined function become such variables.
        """
        declared, written = _declarations_and_writes(self.facts, body)
        names = [node.name for node in declared]
        self.computed, self.settled = written | set(names), set()
        left = [
            node
            for node in declared
            if names.count(node.name) == 1
            and node.name not in written
            and _is_movable(node)
            and not _is_shared(node)
            and _is_harmless(node.initial_value)
            and self.values.value(node.initial_value)
        ]
        while left:
            known = [n for n in left if not _names(n.initial_value) & self.computed]
            if not known:
                return
            self.settled.update(node.name for node in known)
            self.computed -= self.settled
            left = [node for node in left if node not in known]

    def entered(self, statement, edits):
        """Temporarily enter the arm with a barrier, saving each changed list in ``edits``."""
        parts = self.parts(statement)
        if parts is not None:
            return self.entered(A.BlockNode(_statements(parts[1])), edits)
        for statements in _lists(statement):
            if statements and self.facts.synchronizes(statements):
                edits.append((statements, statements[:]))
                statements[:] = [self.entered(inner, edits) for inner in statements]
        return statement

    def guarded(self, body, taken, otherwise=None):
        """The statements of ``body`` for the invocations that ``taken`` names, and its barriers for all."""
        shared, declared, settled, result, segment = [], [], [], [], []
        elsewhere = _names(_statements(otherwise))

        def close():
            nonlocal otherwise, segment
            if segment or otherwise is not None:
                condition = A.IdentifierNode(taken)
                result.append(A.IfNode(condition, A.BlockNode(segment), otherwise))
            segment, otherwise = [], None

        for position, item in enumerate(body):
            if self.facts.synchronizes([item]):
                close()
                result += self.shared(item, taken)
            elif _returns(item) or _leaves(item):
                raise _Unreachable
            elif isinstance(item, A.VariableNode) and _is_shared(item):
                shared.append(item)
            elif isinstance(item, A.VariableNode) and item.name in self.settled:
                settled.append(item)
            elif (
                isinstance(item, A.VariableNode)
                and (
                    not _is_movable(item)
                    or getattr(item.var_type, "name", None) == "ptr"
                )
                and not self.outlives(item, body[position + 1 :])
            ):
                segment.append(item)
            elif isinstance(item, A.VariableNode):
                segment += self.moved(item)
                declared.append(item)
            else:
                segment.append(item)
        if {item.name for item in [*shared, *settled, *declared]} & elsewhere:
            raise _Unreachable  # The other branch means another variable of that name.
        close()
        for item in declared:
            if not isinstance(item.var_type, A.ArrayType):
                item.initial_value = zero_value(item.var_type)
            item.qualifiers = [
                q for q in item.qualifiers or [] if str(q) not in _CONSTANT
            ]
            item.is_mutable = True
        return [*shared, *settled, *declared, *result]

    def shared(self, item, taken):
        """The statements in place of ``item``, which holds a barrier."""
        if self.facts.is_barrier(item):
            return [item]
        if isinstance(item, A.BlockNode):
            return [A.BlockNode(self.guarded(item.statements, taken))]
        if isinstance(item, A.ExpressionStatementNode):
            return [self.called(item, taken)]
        parts = self.parts(item)
        if parts is None and isinstance(item, A.IfNode):
            return [A.BlockNode(self.arms(item, taken))]
        if parts is not None:
            condition, branch, otherwise = parts
            inner = self.unique("taken")
            both = A.BinaryOpNode(A.IdentifierNode(taken), "&&", condition)
            flag = A.VariableNode(inner, A.PrimitiveType("bool"), initial_value=both)
            if otherwise is not None:
                otherwise = A.BlockNode(
                    [A.IfNode(A.IdentifierNode(taken), otherwise, None)]
                )
            made = self.guarded(_statements(branch), inner, otherwise)
            return [A.BlockNode([flag, *made])]
        if isinstance(item, A.ForNode) and self.counts(item):
            made = self.guarded(_statements(item.body), taken)
            item.body = A.BlockNode(made)
            return [item]
        if isinstance(item, A.SwitchNode) and self.chooses(item):
            for statements in _lists(item):
                self.guard_case(statements, taken)
            return [item]
        if isinstance(item, _LOOPS):
            return [A.BlockNode(self.rounds(item, taken))]
        raise _Unreachable

    def called(self, item, taken):
        """The call ``item`` of a function that holds a barrier, for every invocation."""
        held = _Exits(self.facts, self.function, self.values)
        held.flag, held.indirect = taken, _exit_names(self.function)[1]
        try:
            return held._held_call(item)
        except _Unproven:
            raise _Unreachable from None

    def chooses(self, switch):
        """Whether every invocation can compute what ``switch`` tests and finds the same."""
        value = switch.expression
        return (
            switch.default_case is None
            and self.values.value(value)
            and not _names(value) & self.computed
        )

    def guard_case(self, statements, taken):
        """Guard one case of a ``switch`` that every invocation enters."""
        if not statements:
            return
        body, end = _statements(statements), []
        while len(body) == 1 and isinstance(body[0], A.BlockNode):
            body = _statements(body[0])
        if isinstance(body[-1], A.BreakNode):
            body, end = body[:-1], [body[-1]]
        statements[:] = [A.BlockNode(self.guarded(body, taken)), *end]

    def counts(self, loop):
        """Whether every invocation can run the header of ``loop`` and finds the same number of rounds."""
        counter = loop.init
        if (
            not isinstance(counter, A.VariableNode)
            or counter.name in _computed(self.facts, loop.body)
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

    def outlives(self, declaration, following):
        """Whether a statement of ``following`` behind the next barrier uses the variable of ``declaration``."""
        for position, item in enumerate(following):
            if self.facts.synchronizes([item]):
                return declaration.name in _names(following[position:])
        return False

    def moved(self, declaration):
        """The assignments that ``declaration`` leaves behind when its variable is declared before the branch."""
        value = declaration.initial_value
        if not _is_movable(declaration):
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


def _lists(statement):
    """The statement lists directly inside a block, a branch, a loop or a ``switch``."""
    if isinstance(statement, A.SwitchNode):
        return [case.statements for case in statement.cases]
    return _branches(statement)


def _leaves(statement, jumps=(A.BreakNode, A.ContinueNode)):
    """Whether a jump in ``statement`` leaves a loop or a ``switch`` around it."""
    if isinstance(statement, jumps):
        return True
    if isinstance(statement, A.SwitchNode):
        jumps = A.ContinueNode
    return not isinstance(statement, _LOOPS) and any(
        _leaves(child, jumps) for child in child_values(statement)
    )


def _is_movable(declaration):
    """Whether the variable of ``declaration`` can be declared first and assigned later."""
    declared = declaration.var_type
    return (
        declared is not None
        and getattr(declared, "name", None) != "auto"
        and not isinstance(declared, (A.PointerType, A.ReferenceType))
        and not (
            isinstance(declared, A.ArrayType) and declaration.initial_value is not None
        )
    )


def _is_harmless(value):
    """Whether an invocation outside the branch can compute ``value`` too: it reads no memory and cannot fail."""
    return value is not None and all(
        isinstance(
            node,
            (
                A.IdentifierNode,
                A.LiteralNode,
                A.CastNode,
                A.MemberAccessNode,
                A.UnaryOpNode,
            ),
        )
        or (isinstance(node, A.BinaryOpNode) and node.operator not in ("/", "%"))
        for node in _nodes(value)
    )


def _computed(facts, body):
    """The names ``body`` declares or may write."""
    declared, written = _declarations_and_writes(facts, body)
    written.update(node.name for node in declared)
    return written


def _declarations_and_writes(facts, body):
    """Keep repeated declarations and count both direct writes and writes through aliases."""
    declared = []
    found = set()
    for node in _nodes(body):
        if isinstance(node, A.VariableNode):
            declared.append(node)
        if isinstance(node, A.UnaryOpNode) and node.operator == "&":
            found.add(_root(node.operand))
        elif isinstance(node, A.FunctionCallNode):
            found.update(map(_root, facts.written_arguments(node)))
        elif (place := _written(node)) is not None:
            found.add(_root(place))
    found.discard(None)
    return declared, found
