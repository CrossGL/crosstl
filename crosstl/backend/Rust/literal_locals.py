"""Types of Rust locals that start as an unsuffixed integer literal, or as ``None``.

``let mut i = 0;`` declares an ``i32`` only when nothing else tells its type (The Rust Reference, "Integer literal
expressions"). In ``i += 1; return Some(i);`` of a function returning ``Option<u32>`` it is a ``u32``, and a target
that reads it as a signed integer divides, shifts and compares other values, or refuses the narrowing conversion.
:meth:`RustLiteralLocalMixin.infer_literal_local_type` looks for the first use that names the type.
"""

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    MemberAccessNode,
    UnaryOpNode,
    VariableNode,
)
from .RustAst import (
    ClosureNode,
    ConstNode,
    ForNode,
    FunctionCallNode,
    LetNode,
    RangeNode,
    StaticNode,
    TupleNode,
)
from .value_types import _is_unsuffixed_numeric_literal, walk_nodes

__all__ = ["RustLiteralLocalMixin"]

_SAME_TYPE = frozenset({"+", "-", "*", "/", "%", "&", "|", "^"})
_COMPARISONS = frozenset({"==", "!=", "<", ">", "<=", ">="})
_ASSIGNMENTS = frozenset({"=", *(f"{operator}=" for operator in _SAME_TYPE)})

# The integer types a CrossGL variable can have in place of the ``int`` its literal declares.
_INTEGERS = {
    "u32": "u32",
    "uint": "u32",
    "usize": "usize",
    "u64": "u64",
    "uint64_t": "u64",
    "i64": "i64",
    "int64_t": "i64",
}


def _name(value):
    return value.name if isinstance(value, VariableNode) else value


class RustLiteralLocalMixin:
    """Members of ``RustToCrossGLConverter`` for locals that integer literals initialize."""

    # ``(names, types)`` while the uses of a local, and of those declared as it, are searched; :meth:`note_expected_type` fills ``types``.
    literal_local = None
    # Whether that local starts as ``None``, ``Ok(..)`` or ``Err(..)``, not as a number.
    variant_local = False

    def note_expected_type(self, value, type_name):
        """Record ``type_name`` when ``value``, which its context gives that type, has the type of the searched local."""
        if self.literal_local is None or not isinstance(type_name, str):
            return
        names, types = self.literal_local
        if self.variant_local:
            known = type_name if self.variant_type(type_name) is not None else None
        else:
            known = _INTEGERS.get(self.normalize_receiver_type(type_name))
        if known is not None and self._has_type_of(value, names):
            types.append(known)

    def infer_loop_variable_type(self, loop):
        """Record the types of what ``loop`` gives its variables in the inference scope."""
        self._add_loop_types(loop.pattern, self._visited_type(loop.iterable))

    def _add_loop_types(self, pattern, visited):
        if isinstance(pattern, TupleNode):
            parts = visited if isinstance(visited, tuple) else ()
            for index, element in enumerate(pattern.elements):
                self._add_loop_types(
                    element, parts[index] if index < len(parts) else None
                )
        elif isinstance(pattern, str):
            if isinstance(visited, tuple):
                visited = None
            self.current_name_alias_scope()[pattern] = f"{pattern} (inferred)"
            self.add_value_type(f"{pattern} (inferred)", visited)

    def _visited_type(self, source):
        """The type of an element that a loop over ``source`` visits; ``(a, b)`` where that is a pair."""
        if isinstance(source, RangeNode):
            for bound in (source.start, source.end):
                if bound is not None and not _is_unsuffixed_numeric_literal(bound):
                    return self.infer_value_type(bound)
            return "i32"
        if isinstance(source, FunctionCallNode) and isinstance(
            source.name, MemberAccessNode
        ):
            visited = self._visited_type(source.name.object)
            if source.name.member == "enumerate":
                return "usize", visited
            if source.name.member == "zip" and source.args:
                return visited, self._visited_type(source.args[0])
            return visited
        return self.array_element_type(self.infer_value_type(source))

    def _has_type_of(self, value, names):
        """Whether ``value`` is arithmetic with the type of one of the locals ``names``."""
        if isinstance(value, BinaryOpNode):
            if value.op in {"<<", ">>"}:
                return self._has_type_of(value.left, names)
            return value.op in _SAME_TYPE and (
                self._has_type_of(value.left, names)
                or self._has_type_of(value.right, names)
            )
        if isinstance(value, UnaryOpNode):
            return value.op in {"-", "!", "~"} and self._has_type_of(
                value.operand, names
            )
        return isinstance(_name(value), str) and _name(value) in names

    def infer_literal_local_type(self, let, statements, return_type=None):
        """The type the first use in ``statements`` gives the local of ``let``, or ``None`` for an ``i32``.

        ``let mut nearest = None;`` takes the type of what it is assigned or returned as in the same way.

        ``return_type`` is the type of the value ``statements`` end with, when they end a function.
        """
        if not isinstance(let.name, str) or not let.name.isidentifier():
            return None
        variant = self.is_untyped_variant(let.value)
        if not variant and (
            not _is_unsuffixed_numeric_literal(let.value)
            or self.infer_value_type(let.value) not in {"int", "i32"}
        ):
            return None
        previous = self.literal_local, self.variant_local
        self.literal_local, self.variant_local = ({let.name}, []), variant
        names, types = self.literal_local
        try:
            with self.inference_scope():
                for node, _inside_loop in walk_nodes(statements):
                    if (
                        types
                        or isinstance(node, ClosureNode)
                        or any(getattr(node, "pattern", None) == name for name in names)
                    ):
                        break
                    if isinstance(node, ForNode):
                        self.infer_loop_variable_type(node)
                        continue
                    if isinstance(node, LetNode) and isinstance(node.name, str):
                        self.expect_node_types(node, self.current_function_return_type)
                        if node.name in names:
                            break
                        if node.vtype is None and self._has_type_of(node.value, names):
                            names.add(node.name)
                        self.infer_let_type(node)
                        continue
                    self.expect_node_types(node, self.current_function_return_type)
                    self._expect_operand_types(node)
                else:
                    self.expect_type(statements, return_type)
        finally:
            self.literal_local, self.variant_local = previous
        return types[0] if types else None

    def infer_block_locals(self, statements, value):
        """Record the types of the locals that ``statements``, in front of ``value``, declare."""
        for index, statement in enumerate(statements):
            if isinstance(statement, LetNode) and isinstance(statement.name, str):
                if statement.vtype is None:
                    statement.vtype = self.infer_literal_local_type(
                        statement, [*statements[index + 1 :], value]
                    )
                self.infer_let_type(statement)
            elif isinstance(statement, (ConstNode, StaticNode)):
                self.infer_let_type(statement)

    def _expect_operand_types(self, node):
        """Compare the two sides of an operation whose operands have one type."""
        if isinstance(node, ArrayAccessNode):
            self.note_expected_type(node.index, "usize")
            return
        if isinstance(node, BinaryOpNode) and node.op in _SAME_TYPE | _COMPARISONS:
            left, right = node.left, node.right
        elif isinstance(node, AssignmentNode) and node.operator in _ASSIGNMENTS:
            left, right = node.left, node.right
        else:
            return
        for value, other in ((left, right), (right, left)):
            if self._has_type_of(
                value, self.literal_local[0]
            ) and not _is_unsuffixed_numeric_literal(other):
                self.note_expected_type(value, self.infer_value_type(other))
