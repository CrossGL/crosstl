"""Keep mesh-output values needed again in one invocation.

Vulkan forbids an OpLoad from MeshEXT Output storage (VUID-StandaloneSpirv-MeshEXT-07107).
A whole-element assignment to a fixed slot can supply a later use in the same
straight-line block. Save the source value before the output's ABI conversion.
Never infer a value from a different invocation, index, or branch.
"""

from .. import ast as A
from ..semantics.rewrite import clone, set_child
from ..semantics.stage_varyings import slots
from .c_reference_parameters import is_output_parameter
from .generic_pointer_spaces import program_function_nodes


def _mutable_arguments(ast):
    """Call positions that can write back to the mesh element passed to a helper."""
    return {
        (function.name, len(function.parameters), index)
        for function in program_function_nodes(ast)
        for index, parameter in enumerate(function.parameters or ())
        if is_output_parameter(parameter)
        or (
            isinstance(getattr(parameter, "param_type", None), A.ReferenceType)
            and parameter.param_type.is_mutable
        )
    }


def _outputs(generator, body, names, ast):
    """Classify output accesses, including writes through a vector component."""
    parents = {}
    reads, writes, updates = {}, set(), set()
    mutable = None
    for owner, _, _, n in slots(body):
        parents[id(n)] = owner
        if (
            isinstance(n, A.IdentifierNode)
            and n.name in names
            and not (isinstance(owner, A.ArrayAccessNode) and owner.array is n)
        ):
            generator.refuse_lowering(
                f"stage: mesh output '{n.name}' is write-only in Vulkan. A whole-array use cannot "
                "supply a value from a known element"
            )
        if not (
            isinstance(n, A.ArrayAccessNode)
            and isinstance(n.array, A.IdentifierNode)
            and n.array.name in names
        ):
            continue
        top = n
        parent = parents[id(n)]
        while (
            (isinstance(parent, A.MemberAccessNode) and parent.object is top)
            or (isinstance(parent, A.SwizzleNode) and parent.vector_expr is top)
            or (isinstance(parent, A.ArrayAccessNode) and parent.array is top)
        ):
            top = parent
            parent = parents[id(top)]
        if isinstance(parent, A.AssignmentNode) and parent.target is top:
            writes.add(id(n))
            if parent.operator == "=":
                continue
        if isinstance(parent, A.UnaryOpNode) and parent.operator in ("++", "--", "&"):
            writes.add(id(n))
        if isinstance(parent, A.FunctionCallNode):
            if mutable is None:
                mutable = _mutable_arguments(ast)
            name = getattr(parent.function, "name", parent.function)
            for index, arg in enumerate(parent.arguments):
                if arg is top and (name, len(parent.arguments), index) in mutable:
                    updates.add(id(n))
        reads[id(n)] = n
    return reads, writes, updates


def _save(statement, name, outputs, fresh):
    """Evaluate the original right hand side exactly once, in its original block."""
    assignment = getattr(statement, "expression", statement)
    declaration = A.VariableNode(
        fresh(f"{name}_local"), outputs[name], assignment.value
    )
    set_child(assignment, "value", None, A.IdentifierNode(declaration.name))
    return declaration


def _forward(block, accesses, outputs, fresh, literal):
    reads, writes, updates = accesses
    known, saved, after = {}, {}, {}
    for statement in block.statements:
        if not isinstance(
            statement, (A.AssignmentNode, A.ExpressionStatementNode, A.VariableNode)
        ):
            known.clear()
            continue
        expression = getattr(statement, "expression", statement)
        target = expression.target if isinstance(expression, A.AssignmentNode) else None
        uses = list(slots(statement))
        if any(id(n) in writes and n is not target for _, _, _, n in uses):
            # A partial or nested write can invalidate an earlier whole element.
            known.clear()
            continue
        # Substitute reads before a compound update wraps the right hand side.
        for parent, field, key, node in reversed(uses):
            if id(node) not in reads:
                continue
            name = node.array.name
            previous = known.get((name, literal(node.index)))
            if previous is None:
                continue
            copy_back = id(node) in updates
            if copy_back and id(target) in writes and target.array.name == name:
                # An outer assignment to the same element supplies the final value.
                # Do not guess whether a dynamic destination overwrites the call.
                if literal(target.index) is None:
                    continue
                if literal(target.index) == literal(node.index):
                    copy_back = False
            if id(previous) not in saved:
                saved[id(previous)] = _save(previous, name, outputs, fresh)
            value = A.IdentifierNode(saved[id(previous)].name)
            if node is target:
                if expression.operator not in {
                    "+=",
                    "-=",
                    "*=",
                    "/=",
                    "%=",
                    "&=",
                    "|=",
                    "^=",
                    "<<=",
                    ">>=",
                }:
                    continue
                combined = A.BinaryOpNode(
                    value, expression.operator[:-1], expression.value
                )
                set_child(expression, "value", None, combined)
                expression.operator = "="
            else:
                set_child(parent, field, key, value)
            if copy_back:
                after.setdefault(id(statement), []).append(
                    A.AssignmentNode(clone(node), clone(value))
                )
            del reads[id(node)]
        if id(target) in writes:
            name = target.array.name
            index = literal(target.index)
            if index is None:
                known = {key: prior for key, prior in known.items() if key[0] != name}
            elif expression.operator == "=":
                known[(name, index)] = statement
    if saved:
        result = []
        for statement in block.statements:
            if id(statement) in saved:
                result.append(saved[id(statement)])
            result.append(statement)
            result.extend(after.get(id(statement), ()))
        block.statements[:] = result


def preserve_mesh_output_values(generator, ast, body, outputs, fresh, literal):
    """Materialize only the assignments whose values are read back."""
    if body is None or not outputs:
        return
    accesses = _outputs(generator, body, outputs, ast)
    reads, _, _ = accesses
    if not reads:
        return
    blocks = [node for node in body.walk() if isinstance(node, A.BlockNode)]
    for block in blocks:
        _forward(block, accesses, outputs, fresh, literal)
    for name in sorted({node.array.name for node in reads.values()}):
        generator.refuse_lowering(
            f"stage: mesh output '{name}' is write-only in Vulkan. Reading it needs a preceding "
            "whole-element write to the same constant index in this block"
        )
