"""Widen already-rounded input fragments for software float32 MMA.

Metal's thread_elements view can populate an input matrix by assigning each
lane's pair of narrow values to its two elements. Both narrow formats widen
exactly to float. Use float fragment storage only if every write comes from
the matching narrow vector and the matrix is used solely as a multiply input.
The accumulator, product ordering and lane mapping are unchanged.
"""

from collections import Counter
from copy import deepcopy

from ..ast import (
    AssignmentNode,
    CooperativeMatrixOpNode,
    CooperativeMatrixType,
    FunctionCallNode,
    FunctionNode,
    IdentifierNode,
    MemberAccessNode,
    PrimitiveType,
    VariableNode,
)
from .cooperative_matrix_scratch import exchange_plan

_VECTORS = {"float16": "f16vec2", "bfloat16": "bfloat16vec2"}


def _element(t):
    if isinstance(t, CooperativeMatrixType):
        return getattr(t.element_type, "name", None)
    return None


def _input_type(t):
    return (
        _element(t) in _VECTORS
        and t.fragment_layout == "metal_thread_elements"
        and t.fragment_provenance == "metal_thread_elements_reference_view"
        and t.fragment_mapping == "tile_4x4_row_pair"
        and (t.rows, t.cols, t.subgroup_size, t.elements_per_lane) == (8, 8, 32, 2)
    )


def _inputs(function, signatures, declared, writes, factors):
    """Check all uses of narrow matrix parameters and local temporaries."""
    if function.body is None:
        return True
    nodes = list(function.body.walk())
    variables = [n for n in nodes if isinstance(n, VariableNode)]
    types = [(p.name, p.param_type) for p in function.parameters] + [
        (v.name, v.var_type) for v in variables
    ]
    inputs = {k: t for k, t in types if _input_type(t)}
    if any(v.name in inputs and v.initial_value is not None for v in variables):
        return False
    counts = Counter(k for k, _ in types)
    if any(counts[name] != 1 for name in inputs):
        return False
    declared.update(id(t) for t in inputs.values())
    types = dict(types)
    allowed = set()
    for node in nodes:
        if isinstance(node, AssignmentNode) and isinstance(
            node.target, CooperativeMatrixOpNode
        ):
            op = node.target
            if op.operation != "element" or not op.arguments:
                continue
            dst = op.arguments[0]
            if not isinstance(dst, IdentifierNode) or dst.name not in inputs:
                continue
            component = _element(inputs[dst.name])
            source = node.value
            if not (
                node.operator == "="
                and isinstance(source, MemberAccessNode)
                and source.member in {"x", "y"}
                and isinstance(source.object_expr, IdentifierNode)
                and counts[source.object_expr.name] == 1
                and getattr(types[source.object_expr.name], "name", None)
                == _VECTORS[component]
                and getattr(op.expression_type, "name", None) == component
            ):
                return False
            writes.append(node)
            allowed.add(id(dst))
        elif (
            isinstance(node, CooperativeMatrixOpNode)
            and node.operation == "multiply_accumulate"
        ):
            if len(node.arguments) not in (3, 4):
                return False
            components = []
            for operand in node.arguments[-3:-1]:
                if isinstance(operand, IdentifierNode) and operand.name in inputs:
                    allowed.add(id(operand))
                    components.append(_element(inputs[operand.name]))
                else:
                    components.append(None)
            factors[id(node)] = tuple(components)
        elif isinstance(node, FunctionCallNode):
            params = signatures.get(getattr(node.function, "name", None))
            if params is None or len(params) != len(node.arguments):
                continue
            for p, arg in zip(params, node.arguments):
                if _input_type(p.param_type):
                    if (
                        not isinstance(arg, IdentifierNode)
                        or arg.name not in inputs
                        or _element(p.param_type) != _element(inputs[arg.name])
                    ):
                        return False
                    allowed.add(id(arg))
    return all(
        id(n) in allowed
        for n in nodes
        if isinstance(n, IdentifierNode) and n.name in inputs
    )


def widen_fragment_inputs(program):
    """Return the lowered tree and an optional narrow exchange plan.

    Leave unknown fragment uses to the generator's normal diagnostics.
    """
    narrow = set()
    functions = []
    factors = {}
    for node in program.walk():
        if _element(node) in _VECTORS:
            if not _input_type(node):
                return program, None
            narrow.add(id(node))
        elif isinstance(node, FunctionNode):
            functions.append(node)
        elif isinstance(node, CooperativeMatrixOpNode) and node.operation in {
            "multiply",
            "multiply_accumulate",
        }:
            # Plain products use the same helper with a zero accumulator.
            # Every call must prove its right operand before scratch can pack it.
            factors[id(node)] = (None, None)
    if not narrow:
        return program, None
    counts = Counter(f.name for f in functions)
    if any(
        counts[f.name] != 1 and any(_input_type(p.param_type) for p in f.parameters)
        for f in functions
    ):
        return program, None
    signatures = {f.name: f.parameters for f in functions if counts[f.name] == 1}
    declared, writes = set(), []
    if not all(_inputs(f, signatures, declared, writes, factors) for f in functions):
        return program, None
    if (
        not writes
        or narrow != declared
        or not any(left or right for left, right in factors.values())
    ):
        return program, None
    # Preserve the caller's tree and every field of the matrix contract
    # except the software component type, including the original lane map.
    memo = {}
    lowered = deepcopy(program, memo)
    for identity in narrow:
        matrix = memo[identity]
        matrix.element_type = matrix.generic_args[0] = PrimitiveType("float")
    for original in writes:
        assignment = memo[id(original)]
        element = assignment.target
        element.expression_type = element.vtype = PrimitiveType("float")
        assignment.value = FunctionCallNode(IdentifierNode("float"), [assignment.value])
    return lowered, exchange_plan(program, {right for _, right in factors.values()})
