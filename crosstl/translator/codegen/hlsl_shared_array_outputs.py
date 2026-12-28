"""Per-entry storage of CUDA shared arrays returned through pointer outputs.

Check the lowered module after entry selection. Moving a shared array out of
a helper makes its declaration visible to every entry, but only the entries
that reach the array's loads and stores need that allocation.
"""

from collections import Counter

from .. import ast as A
from ..refusals import DirectXRefusal
from ..semantics.hub_types import call_name, type_from_node
from ..semantics.memory_places import literal_int
from ..semantics.rewrite import iter_subtree_nodes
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


def _uses(function, arrays):
    calls, reads, writes, targets = set(), set(), set(), set()
    local = {p.name for p in function.parameters or ()}
    for node in iter_subtree_nodes(function.body):
        if isinstance(node, A.FunctionCallNode):
            calls.add(call_name(node))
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
    usage = {}
    over = []
    for stage, entry, _ in entries:
        if stage != "compute":
            continue
        pending = [entry]
        seen, loads, stores = set(), set(), set()
        while pending:
            function = pending.pop()
            key = id(function)
            if key in seen:
                continue
            seen.add(key)
            if key not in usage:
                usage[key] = _uses(function, sizes)
            calls, reads, writes = usage[key]
            pending.extend(functions[name] for name in calls if name in functions)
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
