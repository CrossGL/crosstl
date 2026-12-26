"""Pointers that start inside a buffer of a Metal argument buffer, written as the buffer and an index.

A kernel that updates many tensors selects one buffer of an array and moves to its part of it, as PyTorch's optimizers
do::

    device float* param = args.params[t] + offset;
    update(*(param + i), rate);

:mod:`.metal_argument_buffers` replaces a local name for ``args.params[t]`` by that buffer. A name for a place inside the
buffer is no buffer, so :func:`index_argument_buffers` first writes

.. code-block:: c

    device float* param_buffer = args.params[t];
    const uint param_start = offset;
    update(param_buffer[param_start + i], rate);

and passes ``&args.params[t][i]`` for the argument ``args.params[t] + i``. A pointer that is assigned, moved, compared or
returned keeps its form, as does one whose offset has no known integer type.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions, iter_structs
from .match_values import type_node
from .rewrite import child_slots, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["index_argument_buffers"]


def _is_pointer(declared):
    while isinstance(declared, A.ArrayType):
        declared = declared.element_type
    return isinstance(declared, A.PointerType)


def _sum(left, operator, right):
    return A.BinaryOpNode(left, operator, right)


def _split(value):
    """``(buffer, offset)`` of ``buffer + a - b``, the offset ``None`` when ``value`` is no such sum."""
    if not isinstance(value, A.BinaryOpNode) or value.operator not in ("+", "-"):
        return value, None
    buffer, offset = _split(value.left)
    if offset is not None:
        return buffer, _sum(offset, value.operator, value.right)
    if value.operator == "-":
        return buffer, A.UnaryOpNode("-", value.right)
    return buffer, value.right


class _Offsets(ScopedWalker):
    """Finds the pointers of each function that start inside a buffer, and rewrites what the function does with them."""

    def run(self, function, stage):
        self.found = []
        self.functions = {item.name for item in iter_functions(self.program)}
        super().run(function, stage)
        if not self.found:
            return
        names = [p.name for p in function.parameters or []]
        names += [n.name for n in function.body.walk() if isinstance(n, A.VariableNode)]
        for declaration, buffer, offset, offset_type in self.found:
            name = declaration.name
            uses = list(_uses(function.body, name))
            if names.count(name) != 1 or any(use is None for use in uses):
                continue
            taken = {*names, *(item.name for item in self.program.global_variables)}
            base, start = _free(f"{name}_buffer", taken), _free(f"{name}_start", taken)
            names += [base, start]
            for parent, field, key, form, index in uses:
                total = A.IdentifierNode(start)
                for operator, step in index:
                    total = _sum(total, operator, step)
                element = A.ArrayAccessNode(A.IdentifierNode(base), total)
                set_child(parent, field, key, form(element))
            _replace_statement(
                function.body,
                declaration,
                [
                    A.VariableNode(base, declaration.var_type, buffer),
                    A.VariableNode(start, offset_type, offset, qualifiers=["const"]),
                ],
            )

    def _part(self, value):
        """``(buffer, offset, its type)`` where ``value`` is a place inside a buffer of an argument buffer."""
        buffer, offset = _split(value)
        if offset is None or not self._selects_buffer(buffer):
            return None
        kind = self.scope.infer(offset)
        if kind is None or kind.kind not in "iu" or kind.lanes != 1:
            return None
        return buffer, offset, type_node(kind)

    def _selects_buffer(self, node):
        if not isinstance(self.scope.node_type(node), A.PointerType):
            return False
        while isinstance(node, A.ArrayAccessNode):
            node = node.array_expr
        return isinstance(node, A.MemberAccessNode)

    def visit_declaration(self, node):
        if isinstance(node.var_type, A.PointerType) and node.initial_value is not None:
            part = self._part(node.initial_value)
            if part is not None:
                self.found.append((node, *part))

    def visit(self, node):
        if (
            not isinstance(node, A.FunctionCallNode)
            or call_name(node) not in self.functions
        ):
            return
        for position, argument in enumerate(node.arguments or []):
            part = self._part(argument)
            if part is not None:
                element = A.ArrayAccessNode(part[0], part[1])
                set_child(node, "arguments", position, A.UnaryOpNode("&", element))


def _free(name, taken):
    while name in taken:
        name += "_"
    return name


def _same(element):
    return element


def _uses(node, name):
    """Each use of the pointer ``name`` below ``node``: ``(parent, field, key, form, index)``, or ``None`` for one
    that needs the pointer itself.

    ``form`` makes the new expression of the element, and ``index`` has what the use adds to the pointer.
    """
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        if not isinstance(child, A.ASTNode):
            continue
        used = _used(child, name, isinstance(node, A.FunctionCallNode))
        if used is None:
            if isinstance(child, A.IdentifierNode) and child.name == name:
                yield None
            else:
                yield from _uses(child, name)
            continue
        form, index = used
        for _, step in index:
            if any(_names(step, name)):
                yield None
        yield node, field, key, form, index


def _names(node, name):
    return (
        part
        for part in (node, *node.walk())
        if isinstance(part, A.IdentifierNode) and part.name == name
    )


def _steps(node, name):
    """What ``name + a - b`` adds to the pointer ``name``, or ``None`` for another expression."""
    if isinstance(node, A.IdentifierNode):
        return [] if node.name == name else None
    if isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
        steps = _steps(node.left, name)
        return None if steps is None else [*steps, (node.operator, node.right)]
    return None


def _used(node, name, is_argument):
    """``(form, index)`` where ``node`` reads or writes an element of ``name``, or passes the address of one."""
    if isinstance(node, A.ArrayAccessNode):
        steps = _steps(node.array_expr, name)
        return None if steps is None else (_same, [*steps, ("+", node.index_expr)])
    if isinstance(node, A.UnaryOpNode) and node.operator == "*":
        steps = _steps(node.operand, name)
        return None if steps is None else (_same, steps)
    if isinstance(node, A.PointerAccessNode):
        steps = _steps(node.pointer_expr, name)
        member = node.member
        return (
            None if steps is None else (lambda e: A.MemberAccessNode(e, member), steps)
        )
    if is_argument:
        steps = _steps(node, name)
        return None if steps is None else (lambda e: A.UnaryOpNode("&", e), steps)
    return None


def _replace_statement(node, old, new):
    """Put the statements ``new`` where ``old`` is in a list below ``node``."""
    for value in vars(node).values():
        if isinstance(value, list) and any(item is old for item in value):
            position = next(i for i, item in enumerate(value) if item is old)
            value[position : position + 1] = new
            return True
    return any(
        isinstance(child, A.ASTNode) and _replace_statement(child, old, new)
        for child in (get_child(node, *slot) for slot in list(child_slots(node)))
    )


def index_argument_buffers(program) -> None:
    """Write the places inside the buffers of argument buffers in ``program`` as elements of them."""
    if any(
        _is_pointer(getattr(member, "member_type", None))
        for struct in iter_structs(program)
        for member in getattr(struct, "members", None) or []
    ):
        _Offsets(program).run_program()
