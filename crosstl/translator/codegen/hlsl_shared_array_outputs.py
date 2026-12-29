"""Per-entry storage of CUDA shared arrays returned through pointer outputs.

Check the lowered module after entry selection. Moving a shared array out of
a helper makes its declaration visible to every entry, but only the entries
that reach the array's loads and stores need that allocation.
"""

from collections import Counter

from .. import ast as A
from ..refusals import DirectXRefusal
from ..semantics.hub_types import INT32, UINT32, call_name, type_from_node
from ..semantics.memory_places import literal_int
from ..semantics.rewrite import iter_subtree_nodes
from .array_utils import evaluate_literal_int_expression as integer
from .hlsl_groupshared_bytes import LIMIT


class DirectXSharedArrayOverflow(DirectXRefusal):
    """The reachable shared arrays of a CUDA kernel exceed DirectX's storage limit."""


def _sizes(program):
    moved = set(program.annotations["cuda_shared_arrays"])
    for variable in program.global_variables:
        if variable.name not in moved or "workgroup" not in (variable.qualifiers or ()):
            continue
        array = variable.var_type
        if not isinstance(array, A.ArrayType):
            continue
        count = literal_int(array.size)
        element = type_from_node(array.element_type)
        # A lower bound only. Do not assume HLSL widens a narrow type or
        # inserts any padding, or count arrays with an unknown extent.
        if count and count > 0 and element and element.kind != "b":
            yield variable.name, count * element.lanes * element.bits // 8


_CONTROL = (
    A.IfNode,
    A.SwitchNode,
    A.WhileNode,
    A.DoWhileNode,
    A.LoopNode,
    A.BreakNode,
    A.ContinueNode,
)


def _assigned(node):
    if isinstance(node, A.VariableNode):
        return node.name
    if isinstance(node, A.AssignmentNode):
        return getattr(node.target, "name", None)
    if isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
        return getattr(node.operand, "name", None)
    return None


def _straight_line(body, inputs, bounds, known, by_value):
    """Follow only a straight-line prefix, including the first iteration of entered loops."""

    def may_assign(node):
        # An unknown or inout parameter could change a later loop bound.
        if isinstance(node, A.FunctionCallNode) and call_name(node) not in by_value:
            return any(
                isinstance(a, A.IdentifierNode)
                and (a.name in bounds or a.name in known)
                for a in node.arguments
            )
        name = _assigned(node)
        return name in bounds or name in known

    for statement in body.statements if isinstance(body, A.BlockNode) else [body]:
        if isinstance(statement, _CONTROL):
            return False
        if isinstance(statement, A.BlockNode):
            if not (
                yield from _straight_line(statement, inputs, bounds, known, by_value)
            ):
                return False
            continue
        if isinstance(statement, A.ForNode):
            init, test = statement.init, statement.condition
            # Multiple updates are a list, not a single expression subtree.
            if not isinstance(statement.update, A.ASTNode):
                return False
            if not isinstance(init, A.VariableNode) or any(
                may_assign(n)
                for part in (init, test, statement.update)
                for n in iter_subtree_nodes(part)
            ):
                return False
            start = integer(init.initial_value, known)
            if start is None:
                return False
            first = {**known, init.name: start}
            # A host integer (also divided by a positive constant) can
            # make a zero-based loop run. Do not assign it a host value.
            dynamic = (
                start == 0
                and isinstance(test, A.BinaryOpNode)
                and test.operator == "<"
                and isinstance(test.left, A.IdentifierNode)
                and test.left.name == init.name
                and isinstance(test.right, A.IdentifierNode)
                and test.right.name in bounds
            )
            if not (dynamic or integer(test, first)):
                return False
            if not (
                yield from _straight_line(
                    statement.body, inputs, bounds, first, by_value
                )
            ):
                return False
            continue
        nodes = list(iter_subtree_nodes(statement))
        if any(may_assign(n) for n in nodes):
            return False
        if isinstance(statement, A.VariableNode):
            value = statement.initial_value
            if (
                isinstance(value, A.BinaryOpNode)
                and value.operator == "/"
                and isinstance(value.left, A.IdentifierNode)
                and value.left.name in inputs
                and 0 < (literal_int(value.right) or 0) < (1 << 31)
                and type_from_node(statement.var_type) in (INT32, UINT32)
            ):
                # One division of a full-width input can give a positive
                # bound. Its quotient no longer spans the input range:
                # (n / 65536) / 65536 is zero for every 32-bit n.
                bounds = bounds | {statement.name}
        if not any(
            isinstance(n, A.TernaryOpNode) or getattr(n, "operator", "") in ("&&", "||")
            for n in nodes
        ):
            yield from nodes
        if isinstance(statement, A.ReturnNode):
            return False
    return True


def _uses(function, arrays, inputs, by_value):
    calls, reads, writes, targets = [], set(), set(), set()
    local = {p.name for p in function.parameters or ()}
    for node in _straight_line(function.body, inputs, inputs, {}, by_value):
        if isinstance(node, A.FunctionCallNode):
            calls.append(node)
        elif isinstance(node, A.VariableNode):
            local.add(node.name)
        elif isinstance(node, A.AssignmentNode):
            targets.add(id(node.target))
        elif isinstance(node, A.ArrayAccessNode):
            base = node.array_expr
            if not isinstance(base, A.IdentifierNode) or base.name not in arrays:
                continue
            if any(
                isinstance(i, A.IdentifierNode)
                for i in iter_subtree_nodes(node.index_expr)
            ):
                (writes if id(node) in targets else reads).add(base.name)
    return calls, reads - local, writes - local


def check_shared_array_outputs(program, entries):
    sizes = dict(_sizes(program))
    if sum(sizes.values()) <= LIMIT:
        return
    # Memory lowering has folded constant branches. Follow only unambiguous
    # calls, and charge a declaration at most once per entry, even for aliases.
    counts = Counter(f.name for f in program.functions)
    functions = {f.name: f for f in program.functions if counts[f.name] == 1}
    by_value = {
        f.name
        for f in functions.values()
        if not any(
            {"inout", "out"}.intersection(p.qualifiers or ()) for p in f.parameters
        )
    }
    uniforms = frozenset(
        m.name
        for block in program.cbuffers
        for m in block.members
        if type_from_node(getattr(m, "member_type", None)) in (INT32, UINT32)
    )
    usage = {}
    over = []
    for stage, entry, _ in entries:
        if stage != "compute":
            continue
        pending = [(entry, uniforms)]
        seen, loads, stores = set(), set(), set()
        while pending:
            function, inputs = pending.pop()
            key = id(function), inputs
            if key in seen:
                continue
            seen.add(key)
            if key not in usage:
                usage[key] = _uses(function, sizes, inputs, by_value)
            calls, reads, writes = usage[key]
            for call in calls:
                callee = functions.get(call_name(call))
                if callee is not None:
                    forwarded = frozenset(
                        p.name
                        for p, a in zip(callee.parameters, call.arguments)
                        if isinstance(a, A.IdentifierNode)
                        and a.name in inputs
                        and type_from_node(p.param_type) in (INT32, UINT32)
                    )
                    pending.append((callee, forwarded))
            loads.update(reads)
            stores.update(writes)
        size = sum(sizes[name] for name in loads & stores)
        if size > LIMIT:
            over.append(f"{entry.name} ({size} bytes)")
    if over:
        raise DirectXSharedArrayOverflow(
            f"CUDA shared arrays exceed the DirectX workgroup limit of {LIMIT} bytes "
            f"in {', '.join(over)}"
        )
