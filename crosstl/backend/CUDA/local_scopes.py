"""Which declaration a name of a CUDA or HIP function means ([basic.scope.block]), and what an lvalue is a part of."""

from __future__ import annotations

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    MemberAccessNode,
    RangeForNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)

__all__ = ["lvalue_roots", "scoped_nodes"]

# What these fields declare is visible in the later fields of the statement; other lists are blocks.
_HEADS = frozenset({"init", "args", "condition"})
_ENTER, _LEAVE = object(), object()


class _Declare:
    def __init__(self, node):
        self.node = node


def scoped_nodes(body, names, bind):
    """``(node, names)`` for each node and each name in a list under ``body``, in source order.

    ``names`` maps each visible name to what it stands for. A declaration gives its name what ``bind(node, names)``
    returns, until its block ends; ``None`` takes the name away. The dictionaries are not changed after they are given.
    """
    pending, kept, seen = [body], [], set()
    while pending:
        item = pending.pop()
        if item is _ENTER:
            kept.append(names)
        elif item is _LEAVE:
            names = kept.pop()
        elif isinstance(item, _Declare):
            made = bind(item.node, names)
            names = {**names, str(item.node.name): made}
            if made is None:
                del names[str(item.node.name)]
        elif isinstance(item, (list, tuple)):
            for value in reversed(item):
                if isinstance(value, list):
                    pending += [_LEAVE, value, _ENTER]
                else:
                    pending.append(value)
        elif isinstance(item, str):
            yield item, names
        elif isinstance(item, ASTNode) and id(item) not in seen:
            seen.add(id(item))
            yield item, names
            children = []
            for field, value in vars(item).items():
                if isinstance(item, RangeForNode) and field == "body":
                    children.append(_Declare(item))
                if isinstance(value, ASTNode) or (
                    isinstance(value, (list, tuple)) and field in _HEADS
                ):
                    children.append(value)
                elif isinstance(value, (list, tuple)):
                    children += [_ENTER, value, _LEAVE]
            if isinstance(item, VariableNode):
                children.append(_Declare(item))
            else:
                children = [_ENTER, *children, _LEAVE]
            pending += reversed(children)


def lvalue_roots(node):
    """``(name, access)`` of each variable that the lvalue ``node`` may be, or be a part of.

    ``access`` is ``"[]"`` for an element of the variable, ``"*"`` for something that the variable points to, and
    otherwise empty.
    """
    pending = [(node, "")]
    while pending:
        node, access = pending.pop()
        if isinstance(node, str):
            yield node.strip(), access
        elif isinstance(node, MemberAccessNode):
            pointer = access == "*" or getattr(node, "is_pointer", False)
            pending.append((node.object, "*" if pointer else ""))
        elif isinstance(node, ArrayAccessNode):
            pending.append((node.array, access if access == "*" else "[]"))
        elif isinstance(node, TernaryOpNode):
            pending += [(node.false_expr, access), (node.true_expr, access)]
        elif isinstance(node, AssignmentNode):
            pending.append((node.left, access))
        elif isinstance(node, CastNode):
            if str(node.target_type).rstrip().endswith("&"):
                pending.append((node.expression, access))
        elif isinstance(node, BinaryOpNode) and node.op == ",":
            pending.append((node.right, access))
        elif isinstance(node, FunctionCallNode):
            if node.name == "cuda_comma_expression" and node.args:
                pending.append((node.args[-1], access))
        elif isinstance(node, UnaryOpNode) and node.op in ("++", "--"):
            pending.append((node.operand, access))
        elif isinstance(node, UnaryOpNode) and node.op == "*":
            pointer = node.operand
            if isinstance(pointer, UnaryOpNode) and pointer.op == "&":
                pending.append((pointer.operand, access))
            else:
                pending.append((pointer, "*"))
