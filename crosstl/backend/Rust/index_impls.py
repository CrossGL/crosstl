"""``grid[(row, column)]`` of a type that implements ``Index``, as the place that its ``index`` refers to.

``core::ops::Index::index`` returns a reference, so ``a[i]`` is a place to read, and with ``IndexMut`` one to write (The
Rust Reference, "Array and array index expressions"). CrossGL has no functions that return places. An ``index`` that is
one expression, ``&self.cells[row][column]``, is therefore written where the program indexes; for one with more
statements a read calls the function, and a write is refused.
"""

from __future__ import annotations

from .RustAst import (
    ArrayAccessNode,
    ASTNode,
    FunctionCallNode,
    MemberAccessNode,
    ReferenceNode,
    TupleNode,
)

__all__ = ["RustIndexImplMixin"]


def _bare(type_name):
    text = str(type_name or "").strip()
    while text.startswith("&"):
        text = text[1:].strip().removeprefix("mut ").strip()
    return text


def _names(pattern):
    """The names that the parameter ``(row, column)`` or ``i`` binds, or ``None`` for another pattern."""
    parts = pattern.elements if isinstance(pattern, TupleNode) else [pattern]
    return parts if all(isinstance(part, str) for part in parts) else None


def _with(node, values):
    """A copy of the expression ``node`` with the names in ``values`` replaced by expressions."""
    if isinstance(node, str):
        return values[node] if node in values else node
    if isinstance(node, list):
        return [_with(item, values) for item in node]
    if isinstance(node, tuple):
        return tuple(_with(item, values) for item in node)
    if not isinstance(node, ASTNode):
        return node
    changed = object.__new__(type(node))
    for name, value in vars(node).items():
        keeps = name in ("member", "op", "operator", "target_type", "vtype")
        setattr(changed, name, value if keeps else _with(value, values))
    return changed


def _reads(node, name):
    if isinstance(node, (list, tuple)):
        return sum(_reads(item, name) for item in node)
    if isinstance(node, ASTNode):
        return sum(_reads(item, name) for item in vars(node).values())
    return int(isinstance(node, str) and node == name)


class RustIndexImplMixin:
    """The ``Index`` implementations of ``RustToCrossGLConverter``."""

    index_impls: dict = {}

    def collect_index_impls(self, ast):
        self.index_impls = {}
        for block in getattr(ast, "impl_blocks", None) or []:
            trait = str(getattr(block, "trait_name", None) or "")
            name = trait.partition("<")[0].strip().rsplit("::", 1)[-1]
            function = next((f for f in block.functions if f.name == "index"), None)
            if name == "Index" and function is not None and len(function.params) == 2:
                owner = _bare(block.struct_name).partition("<")[0]
                self.index_impls.setdefault(owner, []).append(function)

    def user_indexed(self, node):
        """The place, or the call, that the index expression ``node`` of a type with ``Index`` is, else ``None``."""
        if not self.index_impls:
            return None
        receiver = _bare(self.infer_value_type(node.array)).partition("<")[0]
        functions = self.index_impls.get(receiver)
        if not functions:
            return None
        given = node.index.elements if isinstance(node.index, TupleNode) else None
        fitting = [
            function
            for function in functions
            if self._index_arity(function) == (len(given) if given is not None else 1)
        ]
        if len(fitting) != 1:
            return None
        (function,) = fitting
        names = _names(
            getattr(function.params[1], "pattern", None) or function.params[1].name
        )
        body = function.body
        if (
            isinstance(body, list)
            and len(body) == 1
            and isinstance(body[0], ReferenceNode)
            and isinstance(body[0].expression, (ArrayAccessNode, MemberAccessNode))
            and names is not None
        ):
            place = body[0].expression
            values = (
                given
                if given is not None and len(names) == len(given)
                else [node.index]
            )
            if len(names) == len(values) and all(
                _reads(place, name) <= 1 or not self.expression_has_side_effects(value)
                for name, value in zip(names, values)
            ):
                return _with(place, {"self": node.array, **dict(zip(names, values))})
        return FunctionCallNode(MemberAccessNode(node.array, "index"), [node.index])

    @staticmethod
    def _index_arity(function):
        text = _bare(function.params[1].vtype)
        return text.count(",") + 1 if text.startswith("(") else 1
